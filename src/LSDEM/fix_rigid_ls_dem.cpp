/* ----------------------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://www.lammps.org/, Sandia National Laboratories
   LAMMPS development team: developers@lammps.org

   Copyright (2003) Sandia Corporation.  Under the terms of Contract
   DE-AC04-94AL85000 with Sandia Corporation, the U.S. Government retains
   certain rights in this software.  This software is distributed under
   the GNU General Public License.

   See the README file in the top-level LAMMPS directory.
------------------------------------------------------------------------- */

#include "fix_rigid_ls_dem.h"

#include "atom.h"
#include "comm.h"
#include "domain.h"
#include "error.h"
#include "force.h"
#include "group.h"
#include "input.h"
#include "ls_dem_extra.h"
#include "math_const.h"
#include "math_eigen.h"
#include "math_extra.h"
#include "memory.h"
#include "modify.h"
#include "pair.h"
#include "pair_ls_dem.h"
#include "rigid_const.h"
#include "tokenizer.h"

#include "update.h"

#include <cmath>
#include <cfloat> // DBL_MAX
#include <cstring>
#include <map>
#include <set>
#include <unordered_set>

using namespace LAMMPS_NS;
using namespace FixConst;
using namespace MathConst;
using namespace RigidConst;
using namespace LSDEMExtra;

enum {GLOBAL, DISTRIBUTED};
enum {ARRAY, WATERSHED};

static constexpr double EPSILON_VOL_DIFF = 1.0e-6; // 0.0001%
static constexpr int MAX_ITERATIONS = 100; // For surface area integration
static constexpr int RECOMMENDED_MAX_NGRID = 1000; // For local node grid, 10x10x10

// On one rank a periodic ghost shares the immutable watershed bins of its owned atom.
static bool local_watersheds(const Atom *atom, const Comm *comm)
{
  return comm->nprocs == 1 && atom->map_style != Atom::MAP_NONE;
}

static int watershed_slot(Atom *atom, const Comm *comm, Error *error, int j)
{
  if (j < atom->nlocal || !local_watersheds(atom, comm)) return j;
  const int local = atom->map(atom->tag[j]);
  if (local < 0 || local >= atom->nlocal)
    error->one(FLERR, "Missing owned watershed for periodic ghost");
  return local;
}

/* ---------------------------------------------------------------------- */

bool FixRigidLSDEM::grains_by_molecule() const
{
  return rstyle == RigidConst::MOLECULE;
}

/* ---------------------------------------------------------------------- */

FixRigidLSDEM::FixRigidLSDEM(LAMMPS *lmp, int narg, char **arg) :
    FixRigid(lmp, narg, arg), id_fix(nullptr),  global_grids(nullptr),
    grid_style(nullptr), grid_min(nullptr), grid_stride(nullptr), grid_scale(nullptr),
    grid_index(nullptr), grid_size(nullptr), grid_vol(nullptr), node_area(nullptr), node_index(nullptr),
    quatd2g(nullptr), gridfiles(nullptr), quat_custom(nullptr), dist_grid_values(nullptr), dist_grid_min(nullptr)
{
  maxcut = -1;
  ls_read_flag = 0;
  quatd2g_flag = 0;

  global_flag = 0;
  distributed_flag = 0;
  storage_mode = ARRAY;
  nmax_distributed = 0;

  n_extra_attributes = 3;
  maxexchange = 0;
  comm_border = 1;

  // always write restart file
  restart_file = 1;
  duplicate_data = 0;

  int iarg = 0;
  while (iarg < narg) {
    if (strcmp(arg[iarg], "ls/storage") == 0) {
      if (iarg + 2 > narg)
        utils::missing_cmd_args(FLERR, fmt::format("fix {} ls/storage", style), error);
      if (strcmp(arg[iarg + 1], "array") == 0)
        storage_mode = ARRAY;
      else if (strcmp(arg[iarg + 1], "watershed") == 0)
        storage_mode = WATERSHED;
      else
        error->all(FLERR, "Illegal fix {} command option ls/storage {}", style, arg[iarg + 1]);
      iarg += 2;
    } else if (strcmp(arg[iarg], "duplicate/data") == 0) {
      duplicate_data = 1;
      iarg += 1;
    } else {
      iarg ++;
    }
  }

  if (!inpfile)
    error->all(FLERR, "Must specify infile with level set for fix rigid/ls/dem");

  memory->create(grid_style, nbody, "rigid/ls/dem:grid_style");
  memory->create(grid_min, nbody, 3, "rigid/ls/dem:grid_min");
  memory->create(grid_stride, nbody, "rigid/ls/dem:grid_stride");
  memory->create(grid_scale, nbody, "rigid/ls/dem:grid_scale");
  memory->create(grid_index, nbody, "rigid/ls/dem:grid_index");
  memory->create(grid_size, nbody, 3, "rigid/ls/dem:grid_size");
  grid_radius.resize(nbody);
  memory->create(grid_vol, nbody, "rigid/ls/dem:grid_vol");
  memory->create(node_area, nbody, "rigid/ls/dem:node_area");
  memory->create(quatd2g, nbody, 4, "rigid/ls/dem:quatd2g");
  memory->create(gridfiles, nbody, MAXLINE, "rigid/ls/dem:gridfiles");

  atom->add_callback(Atom::BORDER);

  if (langflag)
    error->all(FLERR, "Langevin thermostat not supported with fix rigid/ls/dem");

  // only call FixRigidSmall::setup_bodies_static() once
  reinitflag = 0;
}

/* ---------------------------------------------------------------------- */

FixRigidLSDEM::~FixRigidLSDEM()
{
  // delete extra property/atom fixes

  if (id_fix && modify->nfix) modify->delete_fix(id_fix);
  delete[] id_fix;

  // delete nbody-length arrays

  memory->destroy(grid_style);
  memory->destroy(grid_min);
  memory->destroy(grid_stride);
  memory->destroy(grid_scale);
  memory->destroy(grid_index);
  memory->destroy(grid_size);
  memory->destroy(grid_vol);
  memory->destroy(node_area);
  memory->destroy(node_index);
  memory->destroy(quatd2g);
  memory->destroy(gridfiles);

  memory->destroy(dist_grid_values);
  memory->destroy(dist_grid_min);

  memory->destroy(itensor_custom);
  memory->destroy(quat_custom);

  // delete global memory data

  memory->destroy(global_grids);
}

/* ---------------------------------------------------------------------- */

int FixRigidLSDEM::setmask()
{
  int mask = FixRigid::setmask();
  mask |= PRE_FORCE;
  return mask;
}

/* ---------------------------------------------------------------------- */

void FixRigidLSDEM::post_constructor()
{
  int tmp1, tmp2;
  index_ls_dem_touch_id = atom->find_custom("ls_dem_touch_id", tmp1, tmp2);

  // May be defined by another fix rigid/ls/dem
  if (index_ls_dem_touch_id == -1) {
    // Store positional information of grain on all atoms
    id_fix = utils::strdup(id + std::string("_FIX_PROP_ATOM"));
    modify->add_fix(fmt::format(
      "{} all property/atom d2_ls_dem_n 3 d2_ls_dem_fs 3 i_ls_dem_touch_id ghost yes writedata no",
       id_fix));
    index_ls_dem_touch_id = atom->find_custom("ls_dem_touch_id", tmp1, tmp2);
  }
}

/* ---------------------------------------------------------------------- */

void FixRigidLSDEM::init()
{
  if (!atom->xcom_flag || !atom->omega_flag || !atom->quat_flag  || !atom->grid_index_flag)
    error->all(FLERR, "Pair ls/dem requires atom style ls/dem");

  // Check for other ls/dem fixes

  auto fixlist1 = modify->get_fix_by_style("rigid/ls/dem");
  auto fixlist2 = modify->get_fix_by_style("rigid/small/ls/dem");

  if (fixlist1.size() > 1)
    error->all(FLERR, "Must have no more than one instance of fix rigid/ls/dem");
  if (fixlist2.size() > 1)
    error->all(FLERR, "Must have no more than one instance of fix rigid/small/ls/dem");

  if (fixlist2.size() == 1) {
    auto fix_rigid_small = dynamic_cast<FixRigidSmallLSDEMAccess *>(fixlist2.front());
    if (storage_mode != fix_rigid_small->get_storage_model())
      error->all(FLERR, "Storage mode mismatch between fix rigid/ls/dem and fix rigid/small/ls/dem");
  }

  // Pair cutoff sets size of LS around nodes for distributed case
  auto *pair = dynamic_cast<PairLSDEM *>(force->pair_match("^ls/dem", 0));
  if (!pair) error->all(FLERR, "Fix rigid/ls/dem requires a single ls/dem pair style");
  maxcut = pair->maxcut;

  if (ls_read_flag) {
    FixRigid::init();
    return;
  }
  ls_read_flag = 1;

  // allocate storage for LS-derived quantities (used in FixRigid::init())

  memory->create(itensor_custom, nbody, 6, "rigid:itensor_custom");
  memory->create(quat_custom, nbody, 4, "rigid:quat_custom");

  int iatom, ibody, i, a;
  int dimension = domain->dimension;
  int index_global_grid = 0;
  int *touch_id = atom->ivector[index_ls_dem_touch_id];
  int *mask = atom->mask;

  for (i = 0; i < atom->nlocal; i++)
    if (mask[i] & groupbit)
      touch_id[i] = -1; // set to zero for preexisting atoms (rest set in set_array)

  int *ntotal_global;
  memory->create(ntotal_global, nbody, "rigid/ls/dem:ntotal_global");
  read_quat = read_infile(gridfiles);

  // Read grid dimensions for all bodies
  std::map <std::string, std::set<int>> file_map;
  std::string filename;
  int grid_size_flat, max_grid_size_flat(0);
  min_stride = DBL_MAX;
  for (ibody = 0; ibody < nbody; ibody++) {
    filename.assign(gridfiles[ibody]); // Retrieve file name
    read_gridfile(ibody, 0, filename, grid_size, nullptr); // Get only grid sizes (which 0)
    file_map[filename].insert(ibody);

    // Calculate and save grid properties
    grid_size_flat = grid_size[ibody][0] * grid_size[ibody][1] * grid_size[ibody][2];
    max_grid_size_flat = MAX(max_grid_size_flat, grid_size_flat);
    min_stride = MIN(min_stride, grid_stride[ibody] * grid_scale[ibody]);

    // Store global info
    grid_index[ibody] = -1;
    if (grid_style[ibody] == GLOBAL) {
      global_flag = 1;

      // Reuse a prior grid from the same file unless duplicate/data was requested
      if (!duplicate_data)
        if (file_map.find(filename) != file_map.end())
          for (const auto& jbody : file_map[filename])
            if (grid_index[jbody] != -1)
              grid_index[ibody] = grid_index[jbody];

      // If no global instances, add new index
      if (grid_index[ibody] == -1) {
        grid_index[ibody] = index_global_grid;
        ntotal_global[index_global_grid] = grid_size_flat;
        index_global_grid += 1;
      }
    } else {
      distributed_flag = 1;
    }
  }

  // ------------------------------ //
  // Allocate memory for level sets //
  // ------------------------------ //

  rcell = maxcut / min_stride + 2; // +1 for interpolation +1 for safety

  int nlocal = atom->nlocal;
  if (global_flag) {
    if (index_global_grid == 0)
      error->all(FLERR, "No global grids defined but global_flag set");

    if (storage_mode == WATERSHED) {
      global_ws_tables.resize(index_global_grid);
      global_ws_buffers.resize(index_global_grid);
    } else {
      memory->create_ragged(global_grids, index_global_grid, ntotal_global, "rigid/ls/dem:global_grids");
    }
  }

  if (distributed_flag) {
    if (storage_mode == WATERSHED) {
      dist_ws_tables.resize(nlocal);
      dist_ws_buffers.resize(nlocal);
      // calculate nmax_distributed after reading LS (need to perform WS to determine)
    } else {
      for (a = 0; a < 3; a++) subgrid_size[a] = 2 * rcell + 1; // try remove +1 and cast to int
      if (dimension == 2) subgrid_size[2] = 1;
      nmax_distributed = subgrid_size[0] * subgrid_size[1] * subgrid_size[2];
      // calculate nmax_distributed early for arrays b/c needed to allocate
    }
  }

  grow_arrays(atom->nmax);

  // --------------------------------- //
  // If watershed, calculate node type //
  // --------------------------------- //

  std::vector <std::set <int>> node_bins;
  std::vector <std::set <int>> node_buffer_bins;
  int *global_node_bins = nullptr;
  if (storage_mode == WATERSHED) {

    int max_node_index = -1;
    // Later update with an O(nlocal) operation instead of O(nlocal*nbody)
    for (ibody = 0; ibody < nbody; ibody++) {
      tagint min_id = MAXTAGINT;
      tagint *tag = atom->tag;
      for (i = 0; i < nlocal; i++) {
        if (!(mask[i] & groupbit)) continue;
        if (body[i] != ibody) continue;
        min_id = MIN(min_id, tag[i]);
      }

      MPI_Allreduce(MPI_IN_PLACE, &min_id, 1, MPI_LMP_TAGINT, MPI_MIN, world);

      for (i = 0; i < nlocal; i++) {
        if (!(mask[i] & groupbit)) continue;
        if (body[i] != ibody) continue;
        // the difference of two tags is a tagint, check it fits the int node index
        const tagint inode = tag[i] - min_id;
        if ((inode < 0) || (inode > MAXSMALLINT))
          error->one(FLERR,
                     "Node index {} of atom {} on body {} with smallest atom ID {} is out of "
                     "range, the atom IDs of each body should be consecutive",
                     inode, tag[i], ibody, min_id);
        node_index[i] = (int) inode;
        max_node_index = MAX(max_node_index, node_index[i]);
      }
    }

    MPI_Allreduce(MPI_IN_PLACE, &max_node_index, 1, MPI_INT, MPI_MAX, world);

    node_bins.resize(max_node_index + 1);
    node_buffer_bins.resize(max_node_index + 1);
  }

  // ------------------------------ //
  // Read and store level sets      //
  // ------------------------------ //

  double *temp_grid_values;
  memory->create(temp_grid_values, max_grid_size_flat, "rigid/lsdem:temp_grid_values");

  double **x = atom->x;
  double **quat_atom = atom->quat;

  double dx[3];
  int error_code, error_code_global, index_global;
  int nmax_node_bins = -1;
  for (const auto& pair : file_map) { // Loop over <filename, [bodyIDs]>
    filename = pair.first;
    read_gridfile(-1, 1, filename, nullptr, temp_grid_values);
    const int first = *pair.second.begin();
    const double radius = full_grid_bound(grid_size[first], grid_min[first], grid_stride[first],
                                          temp_grid_values);

    // Compute grain properties (volume, area, inertia...) for each body using this grid
    for (ibody = 0; ibody < nbody; ibody++) {
      if (pair.second.find(ibody) == pair.second.end())
        continue;
      grid_radius[ibody] = radius < 0.0 ? radius : radius * grid_scale[ibody];
      compute_grain_properties(ibody, temp_grid_values, filename);
    }

    // Start handling memory of LS grid

    index_global = -1;
    if (global_flag) {
      // Check if this file used by a body with global memory
      for (const auto& jbody : pair.second) {
        if (grid_style[jbody] == GLOBAL) {
          index_global = grid_index[jbody];
          break;
        }
      }
    }

    if (storage_mode == ARRAY) {
      if (global_flag) {
        if (index_global != -1)
          for (int n = 0; n < ntotal_global[index_global]; n++)
            // Unscaled values stored globally to avoid duplicating memory
            global_grids[index_global][n] = temp_grid_values[n];

        // for debugging/benchmarking, copy data
        if (duplicate_data) {
          for (const auto& jbody : pair.second) {
            if (grid_style[jbody] == GLOBAL) {
              int index_global2 = grid_index[jbody];
              for (int n = 0; n < ntotal_global[index_global2]; n++)
                global_grids[index_global2][n] = temp_grid_values[n];
            }
          }
        }
      }

      if (distributed_flag) {
        int max_error = 0;
        for (i = 0; i < atom->nlocal; i++) {
          if (!(mask[i] & groupbit)) continue;
          ibody = body[i];

          // Check if atom belongs to body with distributed memory
          if (pair.second.find(ibody) == pair.second.end())
            continue; // Ideally would have list of all atoms in a rigid body... not sure if exists...

          // Location of atom/node relative to CoM + remap periodically
          MathExtra::sub3(x[i], xcm[ibody], dx);
          domain->minimum_image(FLERR, dx[0], dx[1], dx[2]);

          // Calculate local grid values and minima
          error_code = store_dist_array(i, dimension, grid_size[ibody], subgrid_size, grid_stride[ibody], grid_scale[ibody],
                                        rcell, dx, grid_min[ibody], quat_atom[i], temp_grid_values, dist_grid_min[i], dist_grid_values[i]);

          if (error_code == -1)
            error->one(FLERR, "Unexpected out of bounds error in distributed level set creation, atom {}", atom->tag[i]);

          max_error = MAX(max_error, error_code);
        }

        // reduce once outside the loop over local atoms, since ranks have different numbers of atoms
        MPI_Allreduce(&max_error, &error_code_global, 1, MPI_INT, MPI_MAX, world);
        if (error_code_global && (comm->me == 0))
          error->warning(FLERR,
                         "Level set of a body does not include a large enough buffer for the "
                         "distributed grid cutoff\n"
                         "Local grid padded with BIG values");
      }
    } else {
      // Calculate watershed and temporarily store peratom data

      // First, among all bodies with the same file, pick the one with the smallest id
      tagint target_body = MAXTAGINT;
      for (ibody = 0; ibody < nbody; ibody++) {
        if (pair.second.find(ibody) == pair.second.end())
          continue;
        target_body = MIN(target_body, ibody);
      }


      // Then, calculate the max node index needed for this gridfile and the # of bins
      int nx = grid_size[target_body][0];
      int ny = grid_size[target_body][1];
      int nz = grid_size[target_body][2];
      int nbin = nx * ny * nz;

      // temp_grid_values are the unscaled values of the grid file, so compare them with
      //   the unscaled stride, grid_stride was already multiplied by the scale of the body
      const double stride_file = grid_stride[target_body] / grid_scale[target_body];

      int max_node_index = -1;
      for (i = 0; i < nlocal; i++) {
        if (!(mask[i] & groupbit)) continue;

        ibody = body[i];
        if (pair.second.find(ibody) == pair.second.end())
          continue;
        if (ibody != target_body)
          continue;

        nbin = nx * ny * nz;
        max_node_index = MAX(max_node_index, node_index[i]);
      }
      max_node_index += 1; // zero indexed
      MPI_Allreduce(MPI_IN_PLACE, &max_node_index, 1, MPI_INT, MPI_MAX, world);

      // global_node_bins is indexed by node index, so it needs one entry per node
      if (max_node_index > nmax_node_bins) {
        nmax_node_bins = max_node_index;
        memory->grow(global_node_bins, nmax_node_bins, "rigid/ls/dem:global_node_bins");
      }

      for (int k = 0; k < max_node_index; k ++)
        global_node_bins[k] = -1;

      // Next find the bins which contain nodes
      int currentbin, ix[3];
      double x_local[3], quat_conj[4];
      for (i = 0; i < nlocal; i++) {
        if (!(mask[i] & groupbit)) continue;
        ibody = body[i];
        if (pair.second.find(ibody) == pair.second.end())
          continue;
        if (ibody != target_body)
          continue;

        nx = grid_size[ibody][0];
        ny = grid_size[ibody][1];
        nz = grid_size[ibody][2];
        MathExtra::sub3(x[i], xcm[ibody], dx);
        domain->minimum_image(FLERR, dx[0], dx[1], dx[2]);
        MathExtra::qconjugate(quat_atom[i], quat_conj);
        MathExtra::quatrotvec(quat_conj, dx, x_local);
        MathExtra::sub3(x_local, grid_min[ibody], x_local);
        MathExtra::scale3(1.0 / grid_stride[ibody], x_local);

        ix[0] = static_cast<int>(floor(x_local[0]));
        ix[1] = static_cast<int>(floor(x_local[1]));
        ix[2] = static_cast<int>(floor(x_local[2]));

        // a node outside the grid has no bin, its index would point outside the grid tables
        if ((ix[0] < 0) || (ix[0] >= nx) || (ix[1] < 0) || (ix[1] >= ny) || (ix[2] < 0) || (ix[2] >= nz))
          error->one(FLERR, "Atom {} on body {} lies outside the level set grid of its body", atom->tag[i], ibody);

        currentbin = ix[0] + ix[1] * nx + ix[2] * nx * ny;

        global_node_bins[node_index[i]] = currentbin;
      }
      MPI_Allreduce(MPI_IN_PLACE, global_node_bins, max_node_index, MPI_INT, MPI_MAX, world);
      MPI_Barrier(world);

      // Now, run watershed operation
      int j, ns, newbin, current_walker;
      int max_bins_per_node = -1;
      int ntotal = nlocal + atom->nghost;
      std::vector <int> bin_owners(nbin);
      std::vector <std::unordered_set <int>> walkers;
      std::vector <std::unordered_set <int>> next_walkers;

      for (auto& s : node_bins) s.clear();
      for (auto& s : node_buffer_bins) s.clear();


      walkers.resize(max_node_index);
      next_walkers.resize(max_node_index);
      for (i = 0; i < nbin; i++)
        bin_owners[i] = -1;

      int nwalkers = 0;
      for (i = 0; i < max_node_index; i++) {
        currentbin = global_node_bins[i];

        // Skip if not a bin which contains a node
        if (currentbin < 0) continue;

        // A bin that contains several nodes belongs to the first of them only, otherwise the bin
        //   is in the watershed of each of them and a node of another grain in that bin
        //   is in contact with all of them, sharing one shear history in an order-dependent way
        if (bin_owners[currentbin] != -1) continue;

        bin_owners[currentbin] = i;
        node_bins[i].insert(currentbin);
        walkers[i].insert(currentbin);
        nwalkers++;
      }

      while (nwalkers > 0) {
        // find unvisited sites and add new walkers
        //   if a walker borders a visited site, only add owner to create a buffer

        for (i = 0; i < walkers.size(); i++) {
          for (auto currentbin : walkers[i]) {


            // neighbors across a face of the grid do not exist, the bin index would wrap around
            const int cell[3] = {currentbin % nx, (currentbin / nx) % ny, currentbin / (nx * ny)};
            const int ncell[3] = {nx, ny, nz};
            for (int a = 0; a < dimension; a++) {
              if (a == 0) ns = 1;
              else if (a == 1) ns = nx;
              else ns = nx * ny;
              for (int sign = -1; sign <= 1; sign += 2) {
                if ((cell[a] + sign < 0) || (cell[a] + sign >= ncell[a])) continue;

                newbin = currentbin + sign * ns;
                if (temp_grid_values[newbin] > ws_outer(dimension) * stride_file) continue;
                if (temp_grid_values[newbin] < -rcell * stride_file) continue;

                // if unvisited, add walker
                if (bin_owners[newbin] == -1)
                  next_walkers[i].insert(newbin);
              }
            }
          }
        }

        // add ownership from all of these walkers
        //   break ties depending on which atom owns fewer bins
        for (i = 0; i < max_node_index; i++) {
          for (auto currentbin : walkers[i]) {

            if (bin_owners[currentbin] == -1) {
              bin_owners[currentbin] = i;
              node_bins[i].insert(currentbin);
            } else {
              j = bin_owners[currentbin];
              if (node_bins[i].size() < node_bins[j].size()) {
                bin_owners[currentbin] = i;
                node_bins[i].insert(currentbin);
                node_bins[j].erase(currentbin);
              }
            }
          }
        }

        // replace walkers
        std::swap(walkers, next_walkers);
        nwalkers = 0;
        for (i = 0; i < max_node_index; i++) {
          next_walkers[i].clear();
          nwalkers += walkers[i].size();
        }
      }

      // Create buffer: the corners above each owned bin (+x, +y, +z) that the trilinear
      //   interpolation in interpolate_LS_watershed() reads and the node does not own
      for (i = 0; i < max_node_index; i++) {
        for (const auto& currentbin : node_bins[i]) {
          // bins at the upper face of the grid have no buffer bins beyond that face
          const int cx = currentbin % nx;
          const int cy = (currentbin / nx) % ny;
          const int cz = currentbin / (nx * ny);
          for (int dx = 0; dx <= 1; dx++) {
            for (int dy = 0; dy <= 1; dy++) {
              for (int dz = 0; dz <= 1; dz++) {
                if (dx == 0 && dy == 0 && dz == 0) continue;
                if (dimension == 2 && dz != 0) continue;
                if ((cx + dx >= nx) || (cy + dy >= ny) || (cz + dz >= nz)) continue;
                newbin = currentbin + dx + dy * nx + dz * nx * ny;
                if (bin_owners[newbin] != i)
                  node_buffer_bins[i].insert(newbin);
              }
            }
          }
        }
      }

      // Relocate bins to global per-grain/node-type storage
      if (index_global != -1) {
        global_ws_tables[index_global].resize(max_node_index);
        global_ws_buffers[index_global].resize(max_node_index);

        for (i = 0; i < max_node_index; i++) {
          for (auto bin : node_bins[i])
            global_ws_tables[index_global][i].insert(std::make_pair(bin, temp_grid_values[bin]));
          for (auto bin : node_buffer_bins[i])
            global_ws_buffers[index_global][i].insert(std::make_pair(bin, temp_grid_values[bin]));
        }


        // for debugging/benchmarking, copy data
        if (duplicate_data) {
          for (const auto& jbody : pair.second) {
            if (grid_style[jbody] == GLOBAL) {
              int index_global2 = grid_index[jbody];

              global_ws_tables[index_global2].resize(max_node_index);
              global_ws_buffers[index_global2].resize(max_node_index);

              for (i = 0; i < max_node_index; i++) {
                for (auto bin : node_bins[i])
                  global_ws_tables[index_global2][i].insert(std::make_pair(bin, temp_grid_values[bin]));
                for (auto bin : node_buffer_bins[i])
                  global_ws_buffers[index_global2][i].insert(std::make_pair(bin, temp_grid_values[bin]));
              }
            }
          }
        }

      } else {
        int nt, size_sum;
        for (i = 0; i < nlocal; i++) {
          if (!(mask[i] & groupbit)) continue;

          ibody = body[i];
          if (pair.second.find(ibody) == pair.second.end())
            continue;

          nt = node_index[i];
          size_sum = (int) (node_bins[nt].size() + node_buffer_bins[nt].size());
          max_bins_per_node = MAX(max_bins_per_node, size_sum);

          for (auto bin : node_bins[nt])
            dist_ws_tables[i].insert(std::make_pair(bin, temp_grid_values[bin]));
          for (auto bin : node_buffer_bins[nt])
            dist_ws_buffers[i].insert(std::make_pair(bin, temp_grid_values[bin]));
        }
      }
    }
  }

  memory->destroy(temp_grid_values);
  memory->destroy(ntotal_global);
  memory->destroy(global_node_bins);

  // ------------------------------ //
  // Set communication variables    //
  // ------------------------------ //

  if (storage_mode == WATERSHED) {
    comm_border = 2; // +1 for body index (always run), +1 for node index
    maxexchange = 1;
    if (distributed_flag) {
      int max_nbins = 0;
      for (i = 0; i < nlocal; i++)
        if (mask[i] & groupbit)
          max_nbins = MAX(max_nbins, int(dist_ws_tables[i].size()) + int(dist_ws_buffers[i].size()));
      MPI_Allreduce(&max_nbins, &nmax_distributed, 1, MPI_INT, MPI_MAX, world);

      maxexchange += 3 + 2 * nmax_distributed;  // +2 for # of owned & buffer bins, +1 for dist flag
      comm_border += 3 + 2 * nmax_distributed; // +2 x # bins for bin, value pairs
    }
  } else {
    comm_border = 1; // +1 for body index (always run)
    if (distributed_flag) {
      maxexchange = nmax_distributed + 5;  // +1 for flag to indicate whether grid info included
      comm_border += nmax_distributed + 4; // +1 for flag, +3 for minimum values
    }
  }

  FixRigid::init();

  // check all atoms belong to a LS body

  for (int i = 0; i < atom->nlocal; i++)
    if ((mask[i] & groupbit) && body[i] < 0)
      error->one(FLERR, "Atom {} in fix rigid/ls/dem group but not assigned to a body", atom->tag[i]);
}


/* ---------------------------------------------------------------------- */

void FixRigidLSDEM::setup_pre_force(int /*vflag*/)
{
  // the rotation from the body frame to the LS grid is computed once, after the atoms
  //   have moved to their ranks, but before the forces of the first setup
  // the body frame is not recomputed in later runs (reinitflag = 0), so it stays valid,
  //   whereas quat_custom from the infile holds the orientation before the first run

  if (!quatd2g_flag) {
    int iatom;
    int *mask = atom->mask;
    double quat_conj[4];
    int *q2g_owner;
    memory->create(q2g_owner, nbody, "rigid/ls/dem:q2g_owner");
    for (int ibody = 0; ibody < nbody; ibody++) {

      // calculate relative rotation from inerital frame to LS grid
      //   assume all atoms in body have equivalent initial quaterions
      //   (user could incorrectly use diplace_atoms on subset)
      // bodies are replicated but only ranks with a local atom of the body can compute this,
      //   so the lowest such rank computes it and it is summed with zeros from all other ranks
      q2g_owner[ibody] = comm->nprocs;
      quatd2g[ibody][0] = quatd2g[ibody][1] = quatd2g[ibody][2] = quatd2g[ibody][3] = 0.0;
      for (iatom = 0; iatom < atom->nlocal; iatom++) {
        if (!(mask[iatom] & groupbit)) continue;
        if (body[iatom] == ibody) break;
      }
      if (iatom == atom->nlocal) continue;

      q2g_owner[ibody] = comm->me;
      MathExtra::qconjugate(quat[ibody], quat_conj);
      if (read_quat)
        MathExtra::quatquat(quat_conj, quat_custom[ibody], quatd2g[ibody]);
      else
        MathExtra::quatquat(quat_conj, atom->quat[iatom], quatd2g[ibody]);
    }

    MPI_Allreduce(MPI_IN_PLACE, q2g_owner, nbody, MPI_INT, MPI_MIN, world);
    for (int ibody = 0; ibody < nbody; ibody++) {
      if (q2g_owner[ibody] == comm->nprocs)
        error->all(FLERR, "Rigid body {} has no atoms in fix rigid/ls/dem", ibody + 1);
      if (q2g_owner[ibody] != comm->me)
        quatd2g[ibody][0] = quatd2g[ibody][1] = quatd2g[ibody][2] = quatd2g[ibody][3] = 0.0;
    }
    if (nbody) MPI_Allreduce(MPI_IN_PLACE, &quatd2g[0][0], 4 * nbody, MPI_DOUBLE, MPI_SUM, world);
    memory->destroy(q2g_owner);

    memory->destroy(itensor_custom);
    memory->destroy(quat_custom);
    quatd2g_flag = 1;
  }

  // the grain center, orientation, and spin of each atom are otherwise only set in
  //   initial_integrate(), so the forces of the setup and the contact candidates of
  //   the pair style from the neighbor list build of the setup would use values
  //   from the data file or from before the last run
  // omega is only computed from angmom in FixRigid::setup(), after the setup forces
  // the ghost atoms received the old values with the borders, so communicate them again

  for (int ibody = 0; ibody < nbody; ibody++)
    MathExtra::angmom_to_omega(angmom[ibody], ex_space[ibody], ey_space[ibody], ez_space[ibody],
                               inertia[ibody], omega[ibody]);
  set_atom_grain_data();
  comm->forward_comm();
}

/* ---------------------------------------------------------------------- */

void FixRigidLSDEM::initial_integrate(int vflag)
{
  FixRigid::initial_integrate(vflag);
  set_atom_grain_data();
}

/* ----------------------------------------------------------------------
   copy the center, orientation (relative to the LS grid), and spin of each
   body to its local atoms
------------------------------------------------------------------------- */

void FixRigidLSDEM::set_atom_grain_data()
{
  int *mask = atom->mask;
  double **grain_com = atom->xcom;
  double **grain_quat = atom->quat;
  double **grain_omega = atom->omega;

  int ibody;
  for (int i = 0; i < atom->nlocal; i++) {
    if (!(mask[i] & groupbit)) continue;
    ibody = body[i];

    grain_com[i][0] = xcm[ibody][0];
    grain_com[i][1] = xcm[ibody][1];
    grain_com[i][2] = xcm[ibody][2];

    // calculate rotation from current orientation to LS grid
    MathExtra::quatquat(quat[ibody], quatd2g[ibody], grain_quat[i]);

    grain_omega[i][0] = omega[ibody][0];
    grain_omega[i][1] = omega[ibody][1];
    grain_omega[i][2] = omega[ibody][2];
  }
}

/* ----------------------------------------------------------------------
   Calculation of the forces and torques for LS-DEM grains

   Forces apply at the contact point between a surface atom and a level-set.
   There is no LAMMPS structure for it so forces are applied on nearest atoms
   Torques computed from forces applied at the atom position would be off.
   To avoid this miscalculation:
     1. exact torques are applied on (extended) atoms in pair_ls_dem
     2. torques are not computed from forces on atoms (unlike Fix Rigid)
------------------------------------------------------------------------- */

void FixRigidLSDEM::compute_forces_and_torques()
{
  int i, ibody;

  // sum over atoms to get force and torque on rigid body

  int *mask = atom->mask;
  double **f = atom->f;
  double **torque_one = atom->torque;
  int nlocal = atom->nlocal;

  for (ibody = 0; ibody < nbody; ibody++)
    for (i = 0; i < 6; i++) sum[ibody][i] = 0.0;

  // all particles add forces/torques to body

  for (i = 0; i < nlocal; i++) {
    if (body[i] < 0) continue;
    if (!(mask[i] & groupbit)) continue;
    ibody = body[i];

    sum[ibody][0] += f[i][0];
    sum[ibody][1] += f[i][1];
    sum[ibody][2] += f[i][2];
    sum[ibody][3] += torque_one[i][0];
    sum[ibody][4] += torque_one[i][1];
    sum[ibody][5] += torque_one[i][2];
  }

  MPI_Allreduce(sum[0], all[0], 6 * nbody, MPI_DOUBLE, MPI_SUM, world);

  for (ibody = 0; ibody < nbody; ibody++) {
    fcm[ibody][0] = all[ibody][0];
    fcm[ibody][1] = all[ibody][1];
    fcm[ibody][2] = all[ibody][2];
    torque[ibody][0] = all[ibody][3];
    torque[ibody][1] = all[ibody][4];
    torque[ibody][2] = all[ibody][5];
  }

  // add gravity force to COM of each body

  if (id_gravity) {
    for (ibody = 0; ibody < nbody; ibody++) {
      if (apply_grav[ibody]) {
        fcm[ibody][0] += gvec[0] * masstotal[ibody];
        fcm[ibody][1] += gvec[1] * masstotal[ibody];
        fcm[ibody][2] += gvec[2] * masstotal[ibody];
      }
    }
  }
}

/* ----------------------------------------------------------------------
   initialize one atom's array values, called when atom is created
------------------------------------------------------------------------- */

void FixRigidLSDEM::set_arrays(int i)
{
  FixRigid::set_arrays(i);
  atom->ivector[index_ls_dem_touch_id][i] = -1;
  if (storage_mode == WATERSHED)
    node_index[i] = -1;
}

/* ----------------------------------------------------------------------
   write out restart info for mass, COM, inertia tensor, image flags to file
   identical format to inpfile option, so info can be read in when restarting
   only proc 0 writes list of global bodies to file
------------------------------------------------------------------------- */

void FixRigidLSDEM::write_restart_file(const char *file)
{
  if (comm->me) return;


  auto outfile = std::string(file) + ".rigid";
  FILE *fp = fopen(outfile.c_str(),"w");
  if (fp == nullptr)
    error->one(FLERR,"Cannot open fix rigid restart file {}: {}",outfile,utils::getsyserror());

  utils::print(fp,"# fix rigid mass, COM, inertia tensor info for {} bodies on timestep {}\n\n",nbody,update->ntimestep);
  utils::print(fp,"{}\n",nbody);

  // compute I tensor against xyz axes from diagonalized I and current quat
  // Ispace = P Idiag P_transpose
  // P is stored column-wise in exyz_space

  int xbox,ybox,zbox;
  double p[3][3],pdiag[3][3],ispace[3][3];

  int id;
  for (int i = 0; i < nbody; i++) {
    if (rstyle == SINGLE || rstyle == GROUP) id = i+1;
    else id = body2mol[i];

    MathExtra::col2mat(ex_space[i],ey_space[i],ez_space[i],p);
    MathExtra::times3_diag(p,inertia[i],pdiag);
    MathExtra::times3_transpose(pdiag,p,ispace);

    xbox = (imagebody[i] & IMGMASK) - IMGMAX;
    ybox = (imagebody[i] >> IMGBITS & IMGMASK) - IMGMAX;
    zbox = (imagebody[i] >> IMG2BITS) - IMGMAX;

    double qgrid[4];
    MathExtra::quatquat(quat[i], quatd2g[i], qgrid);

    fprintf(fp,"%d %-1.16e %-1.16e %-1.16e %-1.16e %-1.16e %-1.16e %-1.16e %-1.16e %-1.16e "
            "%-1.16e %-1.16e %-1.16e %-1.16e %-1.16e %-1.16e %-1.16e %d %d %d "
            "%d %-1.16e %s %-1.16e %-1.16e %-1.16e %-1.16e\n",
            id,masstotal[i],xcm[i][0],xcm[i][1],xcm[i][2],ispace[0][0],ispace[1][1],ispace[2][2],
            ispace[0][1],ispace[0][2],ispace[1][2],vcm[i][0],vcm[i][1],vcm[i][2],
            angmom[i][0],angmom[i][1],angmom[i][2],xbox,ybox,zbox,
            grid_style[i], grid_scale[i], gridfiles[i],
            qgrid[0], qgrid[1], qgrid[2], qgrid[3]);
  }

  fclose(fp);
}

/* ----------------------------------------------------------------------
   memory usage of local atom-based arrays
------------------------------------------------------------------------- */

double FixRigidLSDEM::memory_usage()
{
  using WSMap = std::unordered_map<int, double>;

  // each entry is a separate heap allocation holding the key, the value, and a pointer to the
  //   next entry, and the bucket array is one more allocation. The heap adds an 8 byte header
  //   to each allocation and rounds it up to a multiple of 16 bytes, at least 32 bytes (glibc).
  //   A map with a single bucket keeps it inside the map object.
  auto heap_block = [] (double bytes) {
    return MAX(32.0, 16.0 * ceil((bytes + sizeof(std::size_t)) / 16.0));
  };
  auto map_usage = [&heap_block] (const WSMap &map) {
    double bytes = (double) map.size() * heap_block(sizeof(WSMap::value_type) + sizeof(void *));
    if (map.bucket_count() > 1) bytes += heap_block((double) map.bucket_count() * sizeof(void *));
    return bytes;
  };

  auto global_watershed_usage = [&map_usage] (const std::vector<std::vector<WSMap>> &tables) {
    double bytes = (double) tables.capacity() * sizeof(std::vector<WSMap>);
    for (const auto &per_grid : tables) {
      bytes += (double) per_grid.capacity() * sizeof(WSMap);
      for (const auto &map : per_grid) bytes += map_usage(map);
    }
    return bytes;
  };

  auto distributed_watershed_usage = [&map_usage] (const std::vector<WSMap> &tables) {
    double bytes = (double) tables.capacity() * sizeof(WSMap);
    for (const auto &map : tables) bytes += map_usage(map);
    return bytes;
  };

  const int nmax = atom->nmax;
  double bytes = FixRigid::memory_usage();

  bytes += memory->usage(grid_style, nbody);
  bytes += memory->usage(grid_min, nbody, 3);
  bytes += memory->usage(grid_stride, nbody);
  bytes += memory->usage(grid_scale, nbody);
  bytes += memory->usage(grid_index, nbody);
  bytes += memory->usage(grid_size, nbody, 3);
  bytes += grid_radius.capacity() * sizeof(double);
  bytes += memory->usage(grid_vol, nbody);
  bytes += memory->usage(node_area, nbody);
  bytes += memory->usage(quatd2g, nbody, 4);
  bytes += memory->usage(gridfiles, nbody, MAXLINE);
  bytes += memory->usage(itensor_custom, nbody, 6);
  bytes += memory->usage(quat_custom, nbody, 4);

  if (storage_mode == WATERSHED) {
    bytes += memory->usage(node_index, nmax);
    bytes += global_watershed_usage(global_ws_tables);
    bytes += global_watershed_usage(global_ws_buffers);
    bytes += distributed_watershed_usage(dist_ws_tables);
    bytes += distributed_watershed_usage(dist_ws_buffers);
  } else if (distributed_flag) {
    bytes += memory->usage(dist_grid_values, nmax, nmax_distributed);
    bytes += memory->usage(dist_grid_min, nmax, 3);
  }

  if (global_grids) {
    std::unordered_set<int> counted_grids;
    for (int ibody = 0; ibody < nbody; ibody++) {
      if (grid_index[ibody] < 0 ||
          !counted_grids.insert(grid_index[ibody]).second)
        continue;

      bytes += sizeof(double *);
      bytes += (double) grid_size[ibody][0] * grid_size[ibody][1] *
        grid_size[ibody][2] * sizeof(double);
    }
  }

  return bytes;
}



/* ----------------------------------------------------------------------
   allocate atom-based array
------------------------------------------------------------------------- */

void FixRigidLSDEM::grow_arrays(int nmax)
{
  FixRigid::grow_arrays(nmax);

  if (distributed_flag) {
    if (storage_mode == WATERSHED) {
      dist_ws_tables.resize(nmax);
      dist_ws_buffers.resize(nmax);
    } else {
      if (nmax_distributed > RECOMMENDED_MAX_NGRID)
        error->warning(FLERR, "A large per-atom subgrid of size {}x{}x{} is being allocated for "
        "distributed level sets with a cutoff of {} and a min stride of {}",
        subgrid_size[0], subgrid_size[1], subgrid_size[2], maxcut, min_stride);
      memory->grow(dist_grid_values, nmax, nmax_distributed, "rigid/ls/dem:dist_grid_values");
      memory->grow(dist_grid_min, nmax, 3, "rigid/ls/dem:dist_grid_min");
    }
  }

  if (storage_mode == WATERSHED)
    memory->grow(node_index, nmax, "rigid/ls/dem:node_index");
}

/* ----------------------------------------------------------------------
   copy values within local atom-based array
------------------------------------------------------------------------- */

void FixRigidLSDEM::copy_arrays(int i, int j, int /*delflag*/)
{
  FixRigid::copy_arrays(i, j, 0);
  if (storage_mode == WATERSHED) node_index[j] = node_index[i];

  if (distributed_flag) {
    if (body[i] < 0) return;
    if (grid_style[body[i]] != DISTRIBUTED)
      return;

    if (storage_mode == WATERSHED) {
      dist_ws_tables[j].clear();
      dist_ws_buffers[j].clear();

      for (auto entry : dist_ws_tables[i])
        dist_ws_tables[j][entry.first] = entry.second;
      for (auto entry : dist_ws_buffers[i])
        dist_ws_buffers[j][entry.first] = entry.second;

      dist_ws_tables[i].clear();
      dist_ws_buffers[i].clear();

    } else {
      for (int m = 0; m < nmax_distributed; m++)
        dist_grid_values[j][m] = dist_grid_values[i][m];
      dist_grid_min[j][0] = dist_grid_min[i][0];
      dist_grid_min[j][1] = dist_grid_min[i][1];
      dist_grid_min[j][2] = dist_grid_min[i][2];
    }
  }
}

/* ----------------------------------------------------------------------
   pack values for border communication at re-neighboring
------------------------------------------------------------------------- */

int FixRigidLSDEM::pack_border(int n, int *list, double *buf)
{
  int i, j, k;
  int m = 0;

  for (i = 0; i < n; i++) {
    j = list[i];
    buf[m++] = ubuf(body[j]).d;

    if (storage_mode == WATERSHED)
      buf[m++] = ubuf(node_index[j]).d;

    if (distributed_flag) {

      if (body[j] == -1 || grid_style[body[j]] != DISTRIBUTED) {
        buf[m++] = 0;
        continue;
      }
      buf[m++] = 1;

      if (storage_mode == WATERSHED) {
        if (local_watersheds(atom, comm)) continue;
        buf[m++] = (double) (dist_ws_tables[j].size());
        for (auto bin_pair : dist_ws_tables[j]) {
          buf[m++] = ubuf(bin_pair.first).d;
          buf[m++] = bin_pair.second;
        }
        buf[m++] = (double) (dist_ws_buffers[j].size());
        for (auto buffer_pair : dist_ws_buffers[j]) {
          buf[m++] = ubuf(buffer_pair.first).d;
          buf[m++] = buffer_pair.second;
        }
      } else {
        for (k = 0; k < nmax_distributed; k++)
          buf[m++] = dist_grid_values[j][k];
        buf[m++] = dist_grid_min[j][0];
        buf[m++] = dist_grid_min[j][1];
        buf[m++] = dist_grid_min[j][2];
      }
    }
  }
  return m;
}

/* ----------------------------------------------------------------------
   unpack values for border communication at re-neighboring
------------------------------------------------------------------------- */

int FixRigidLSDEM::unpack_border(int n, int first, double *buf)
{
  int i, last, flag;
  std::size_t k;

  int m = 0;
  last = first + n;
  for (i = first; i < last; i++) {
    body[i] = (int) ubuf(buf[m++]).i;

    if (storage_mode == WATERSHED)
      node_index[i] = (int) ubuf(buf[m++]).i;

    if (distributed_flag) {
      flag = buf[m++];
      if (flag == 0) continue; // no grid info for this atom

      if (storage_mode == WATERSHED) {
        if (local_watersheds(atom, comm)) continue;
        m += LSDEMExtra::unpack_watershed_bins(&buf[m], dist_ws_tables[i]);
        m += LSDEMExtra::unpack_watershed_bins(&buf[m], dist_ws_buffers[i]);
      } else {
        for (k = 0; k < nmax_distributed; k++) dist_grid_values[i][k] = buf[m++];
        dist_grid_min[i][0] = buf[m++];
        dist_grid_min[i][1] = buf[m++];
        dist_grid_min[i][2] = buf[m++];
      }
    }
  }

  return m;
}

/* ----------------------------------------------------------------------
   pack values in local atom-based array for exchange with another proc
------------------------------------------------------------------------- */

int FixRigidLSDEM::pack_exchange(int i, double *buf)
{
  int m = FixRigid::pack_exchange(i, buf);

  if (storage_mode == WATERSHED)
    buf[m++] = ubuf(node_index[i]).d;

  if (distributed_flag) {
    if (body[i] == -1 || grid_style[body[i]] != DISTRIBUTED) {
      buf[m++] = 0;
      return m;
    }

    buf[m++] = 1;

    if (storage_mode == WATERSHED) {
      buf[m++] = (double) (dist_ws_tables[i].size());
      for (auto bin_pair : dist_ws_tables[i]) {
        buf[m++] = ubuf(bin_pair.first).d;
        buf[m++] = bin_pair.second;
      }
      buf[m++] = (double) (dist_ws_buffers[i].size());
      for (auto buffer_pair : dist_ws_buffers[i]) {
        buf[m++] = ubuf(buffer_pair.first).d;
        buf[m++] = buffer_pair.second;
      }
    } else {
      for (int n = 0; n < nmax_distributed; n++) buf[m++] = dist_grid_values[i][n];
      buf[m++] = dist_grid_min[i][0];
      buf[m++] = dist_grid_min[i][1];
      buf[m++] = dist_grid_min[i][2];
    }
  }

  return m;
}

/* ----------------------------------------------------------------------
   unpack values in local atom-based array from exchange with another proc
------------------------------------------------------------------------- */

int FixRigidLSDEM::unpack_exchange(int nlocal, double *buf)
{
  int m = FixRigid::unpack_exchange(nlocal, buf);

  if (storage_mode == WATERSHED)
    node_index[nlocal] = (int) ubuf(buf[m++]).i;

  if (distributed_flag) {
    int flag = buf[m++];
    if (flag == 0)
      return m;

    if (storage_mode == WATERSHED) {
      std::size_t n_table = (std::size_t) buf[m++];
      dist_ws_tables[nlocal].clear();
      for (std::size_t k = 0; k < n_table; k++) {
        int bin = ubuf(buf[m++]).i;
        double value = buf[m++];
        dist_ws_tables[nlocal].insert(std::make_pair(bin, value));
      }
      std::size_t n_buffer = (std::size_t) buf[m++];
      dist_ws_buffers[nlocal].clear();
      for (std::size_t k = 0; k < n_buffer; k++) {
        int bin = ubuf(buf[m++]).i;
        double value = buf[m++];
        dist_ws_buffers[nlocal].insert(std::make_pair(bin, value));
      }
    } else {
      for (int n = 0; n < nmax_distributed; n++) dist_grid_values[nlocal][n] = buf[m++];
      dist_grid_min[nlocal][0] = buf[m++];
      dist_grid_min[nlocal][1] = buf[m++];
      dist_grid_min[nlocal][2] = buf[m++];
    }
  }

  return m;
}

/* ----------------------------------------------------------------------
   one-time reading of file names for LS grid
------------------------------------------------------------------------- */

int FixRigidLSDEM::read_infile(char **gridfiles)
{
  tagint id;
  int nchunk, eofflag, nlines, read_quat;
  FILE *fp = nullptr;
  char *eof, *start, *next, *buf;
  char line[MAXLINE] = {'\0'};

  // open file and read and parse first non-empty, non-comment line containing the number of bodies
  if (comm->me == 0) {
    fp = fopen(inpfile,"r");
    if (fp == nullptr)
      error->one(FLERR, "Cannot open fix rigid/ls/dem infile {}: {}", inpfile, utils::getsyserror());
    while (true) {
      eof = fgets(line, MAXLINE, fp);
      if (eof == nullptr) error->one(FLERR, "Unexpected end of fix rigid/ls/dem infile");
      start = &line[strspn(line, " \t\n\v\f\r")];
      if (*start != '\0' && *start != '#') break;
    }
    nlines = utils::inumeric(FLERR, utils::trim(line), true, lmp);
    if (nlines == 0) fclose(fp);
  }
  MPI_Bcast(&nlines, 1, MPI_INT, 0, world);

  // empty file with 0 lines is needed to trigger initial restart file
  // generation when no infile was previously used.

  if (nlines == 0) error->all(FLERR, "Fix rigid/ls/dem requires a nonempty infile");
  else if (nlines < 0) error->all(FLERR, "Fix rigid infile has incorrect format");

  // to confirm all bodies are set in the infile
  for (id = 0; id < nbody; id++)
    grid_scale[id] = -1;

  auto buffer = new char[CHUNK * MAXLINE];
  int nread = 0;
  int me = comm->me;
  while (nread < nlines) {
    nchunk = MIN(nlines - nread, CHUNK);
    eofflag = utils::read_lines_from_file(fp, nchunk, MAXLINE, buffer, me, world);
    if (eofflag) error->all(FLERR, "Unexpected end of fix rigid/ls/dem infile");

    buf = buffer;
    next = strchr(buf, '\n');
    *next = '\0';
    int nwords = utils::count_words(utils::trim_comment(buf));
    *next = '\n';

    read_quat = 0;
    if (nwords == (ATTRIBUTE_PERBODY + n_extra_attributes)) {
      read_quat = 0;
    } else if (nwords == (ATTRIBUTE_PERBODY + n_extra_attributes + 4)) {
      read_quat = 1;
    } else {
      error->all(FLERR, "Incorrect rigid body format in fix rigid/ls/dem file");
    }

    // loop over lines of rigid body attributes
    // tokenize the line into values
    // id = rigid body ID
    // use ID as-is for SINGLE, as mol-ID for MOLECULE, as-is for GROUP

    for (int i = 0; i < nchunk; i++) {
      next = strchr(buf,'\n');
      *next = '\0';

      try {
        ValueTokenizer values(buf);
        id = values.next_tagint();
        if (rstyle == MOLECULE) {
          if (id <= 0 || id > maxmol)
            throw TokenizerException("invalid rigid molecule ID ", std::to_string(id));
          id = mol2body[id];
        } else id--;

        if (id < 0 || id >= nbody)
          throw TokenizerException("invalid_rigid body ID ", std::to_string(id + 1));

        // need early to calculate LS properties
        masstotal[id] = values.next_double();
        xcm[id][0] = values.next_double();
        xcm[id][1] = values.next_double();
        xcm[id][2] = values.next_double();

        values.skip(15);

        grid_style[id] = values.next_int();
        if (grid_style[id] != DISTRIBUTED && grid_style[id] != GLOBAL && grid_style[id] != WATERSHED)
          throw TokenizerException("invalid_rigid memory model ", std::to_string(grid_style[id]));

        if (grid_style[id] == GLOBAL)
          global_flag = 1;
        if (grid_style[id] == DISTRIBUTED)
          distributed_flag = 1;

        if (grid_scale[id] > 0)
          error->one(FLERR, "Duplicate body {} found in infile", id);

        grid_scale[id] = values.next_double();
        if (grid_scale[id] <= 0)
          error->one(FLERR, "Invalid scaling factor {}", grid_scale[id]);

        strcpy(gridfiles[id], values.next_string().data());
        if (read_quat) {
          quat_custom[id][0] = values.next_double();
          quat_custom[id][1] = values.next_double();
          quat_custom[id][2] = values.next_double();
          quat_custom[id][3] = values.next_double();
        }
      } catch (TokenizerException &e) {
        error->all(FLERR, "Invalid fix rigid/ls/dem infile: {}", e.what());
      }
      buf = next + 1;
    }
    nread += nchunk;
  }

  if (comm->me == 0) fclose(fp);
  delete[] buffer;

  // to confirm all bodies are set in the infile
  for (id = 0; id < nbody; id++)
    if (grid_scale[id] <= 0)
      error->all(FLERR, "Body {} not included in infile", id);

  return read_quat;
}

/* ----------------------------------------------------------------------
   read per rigid body level-set grid values from user-provided file
   files gridfiles to read from stored previously by readfile() function
   first line = grid_sizex grid_sizey grid_sizez
   followed by grid_sizex * grid_sizey * grid_sizez lines of level set values at the grid points
   which = 0, read only the size of the level-set grid
   which = 1, read the values of the level-set grid
------------------------------------------------------------------------- */

void FixRigidLSDEM::read_gridfile(int ibody, int which, std::string filename, int **grid_size, double *grid_values)
{
  int dim = domain->dimension;
  int grid_shape_buf[3];
  double grid_size_buf[4];
  int nchunk, eofflag;
  FILE *fp = nullptr;
  char *eof, *start, *next, *buf;
  char line[MAXLINE] = {'\0'};

  // open file and read and parse first non-empty, non-comment line containing the 2 or 3 grid dimensions
  // Broadcast to other procs
  // TODO: there must be a better way to read the first 2,3 lines
  int nlines = 1;
  const char* gridfile = filename.c_str();
  if (comm->me == 0) {
    fp = fopen(gridfile, "r");
    if (fp == nullptr)
      error->one(FLERR, "Cannot open fix rigid/ls/dem gridfile {}: {}", gridfile, utils::getsyserror());
    while (true) {
      eof = fgets(line, MAXLINE, fp);
      if (eof == nullptr) error->one(FLERR,"Unexpected end of fix rigid/ls/dem gridfile");
      start = &line[strspn(line, " \t\n\v\f\r")];
      if (*start != '\0' && *start != '#') break;
    }
    auto grid_shape = utils::split_words(line);
    if (grid_shape.size() != dim)
      error->one(FLERR, "Fix rigid/ls/dem gridfile {} has {} dimensions but simulation is {}D",
                          gridfile, grid_shape.size(), dim);
    for (int idim = 0; idim < dim; idim++)
      grid_shape_buf[idim] = utils::inumeric(FLERR, grid_shape[idim], false, lmp);

    eof = fgets(line, MAXLINE, fp);
    if (eof == nullptr) error->one(FLERR, "Unexpected end of fix rigid/ls/dem gridfile");
    grid_size_buf[0] = utils::numeric(FLERR, utils::trim(line), false, lmp);
    if (grid_size_buf[0] <= 0.0)
      error->one(FLERR, "Grid stride for rigid/ls/dem gridfile {} must be positive", gridfile);

    eof = fgets(line, MAXLINE, fp);
    if (eof == nullptr) error->one(FLERR, "Unexpected end of fix rigid/ls/dem gridfile");
    auto grid_corner = utils::split_words(line);
    if (grid_corner.size() != dim)
      error->one(FLERR, "Fix rigid/ls/dem gridfile {} specifies {} grid corner cooridnates but simulation is {}D",
                          gridfile, grid_corner.size(), dim);
    for (int idim = 0; idim < dim; idim++)
      grid_size_buf[idim + 1] = utils::numeric(FLERR, grid_corner[idim], false, lmp);
    if (which == 0)
      utils::logmesg(lmp, "Reading ls/dem grid data for body {} from file {}\n", ibody, gridfile);
  }
  MPI_Bcast(grid_shape_buf, dim, MPI_INT, 0, world);
  MPI_Bcast(grid_size_buf, dim + 1, MPI_DOUBLE, 0, world);

  for (int idim = 0; idim < dim; idim++)
    nlines *= grid_shape_buf[idim];

  // TODO: I left the 2 lines below from original rigid::readline() notsure if needed
  // empty file with 0 lines is needed to trigger initial restart file
  // generation when no infile was previously used.
  if (nlines == 0) return;
  else if (nlines < 0) error->all(FLERR, "Fix rigid/ls/dem gridfile has incorrect format");

  if (which == 0) {
    // All these quantities are stored per body (grain) because different scaling of the
    // grain size might be applied later. They are needed at the grain level anyway for
    // most memory distribution methods.
    grid_stride[ibody] = grid_size_buf[0];
    for (int idim = 0; idim < dim; idim++) {
      // The grid_size_buf is [stride, xmin, ymin, zmin].
      grid_min[ibody][idim] = grid_size_buf[idim + 1];
      // The grid_shape_buf is [nx, ny, nz]
      grid_size[ibody][idim] = (int) grid_shape_buf[idim];
    }

    if (dim == 2) {
      grid_min[ibody][2] = 0.0;
      grid_size[ibody][2] = 1;
    }

  } else { // change to elif check
    auto buffer = new char[CHUNK * MAXLINE];
    int nread = 0;
    int me = comm->me;
    while (nread < nlines) {
      nchunk = MIN(nlines-nread, CHUNK);
      eofflag = utils::read_lines_from_file(fp, nchunk, MAXLINE, buffer, me, world);
      if (eofflag) error->all(FLERR, "Unexpected end of fix rigid/ls/dem gridfile");

      buf = buffer;
      next = strchr(buf, '\n');
      *next = '\0';
      int nwords = utils::count_words(utils::trim_comment(buf));
      *next = '\n';

      // TODO: there must be a better way than tokenizing single value
      // Kept as is for now to re-use existing rigid::readfile() code
      // Maybe in the future we want to have multiple value per line,
      // In which case it will be useful to have that architecture
      if (nwords != 1)
        error->all(FLERR, "LSDEM gridfile format requires one entry per line");

      // loop over lines of level set grid and tokenize level set values
      for (int i = 0; i < nchunk; i++) {
        next = strchr(buf, '\n');
        *next = '\0';

        try {
          // Level-set values are read into the temporary grid_values array
          ValueTokenizer values(buf);
          grid_values[nread + i] = values.next_double();
        } catch (TokenizerException &e) {
          error->all(FLERR, "Invalid fix rigid/ls/dem gridfile: {}", e.what());
        }
        buf = next + 1;
      }
      nread += nchunk;
    }
    delete[] buffer;
  }
  if (comm->me == 0) fclose(fp);
}

/* ----------------------------------------------------------------------
   Using a full level set, calculate properites of grain
------------------------------------------------------------------------- */

void FixRigidLSDEM::compute_grain_properties(int ibody, double *grid_values, std::string filename)
{
  int dimension = domain->dimension;
  double com_temp[3];

  grid_vol[ibody] = compute_grid_properties(grid_size[ibody], grid_stride[ibody], grid_values, com_temp, itensor_custom[ibody], dimension);

  if (grid_vol[ibody] < 0)
    error->all(FLERR, "Non-inertial reference frame for level set in {}", filename);

  // Check CoM misalignment, would apply forces/rotations at incorrect positions
  double sum[3];
  MathExtra::add3(grid_min[ibody], com_temp, sum);
  if (MathExtra::len3(sum) > (0.5 * grid_stride[ibody])) {
    error->all(FLERR, "Centre of mass computed from LS grid does not agree with provided value, grid min at {} {} {} and CoM computed at {} {} {}",
      grid_min[ibody][0], grid_min[ibody][1], grid_min[ibody][2], com_temp[0], com_temp[1], com_temp[2]);
  }

  // Surface area calculation
  //   default epsilon (diff between inner and outer) = 2x grid stride.

  double area = compute_surface_area(dimension, grid_size[ibody], grid_stride[ibody], grid_values);
  // Test for physical realism
  if (!((area > 0.0) && std::isfinite(area)))
    error->all(FLERR, "Invalid surface area calculated {}", area);
  node_area[ibody] = area;

  // Normalise by number of nodes
  node_area[ibody] /= nrigid[ibody];

  // Scale relevant quantities by grain size

  double scale = grid_scale[ibody];
  double scale2 = scale * scale;
  double scale3 = scale * scale2;
  double density = masstotal[ibody] / grid_vol[ibody];
  grid_stride[ibody] *= scale;
  MathExtra::scale3(scale, grid_min[ibody]);
  if (dimension == 3) {
    node_area[ibody] *= scale2;
    grid_vol[ibody] *= scale3;
    for (int a = 0; a < 6; a++)
      itensor_custom[ibody][a] *= density * scale2 * scale3;
  } else {
    node_area[ibody] *= scale;
    grid_vol[ibody] *= scale2;
    for (int a = 0; a < 6; a++)
      itensor_custom[ibody][a] *= density * scale2 * scale2;
  }
}

/* ----------------------------------------------------------------------
   Find the value of node (atom) i in j's LS grid.
------------------------------------------------------------------------- */

double FixRigidLSDEM::get_ls_value(int i, int j, int currentbin, double *normal, double *x_local)
{
  if (storage_mode == WATERSHED)
    return get_ls_value_watershed(i, j, currentbin, normal, x_local);
  else
    return get_ls_value_array(i, j, normal);
}

/* ---------------------------------------------------------------------- */

int FixRigidLSDEM::get_bin(int i, int j, double *x_local)
{
  double **x = atom->x;
  double **grain_com = atom->xcom;
  double **grain_quat = atom->quat;
  int jbody = body[j];

  // Calculate position of node i in node j's grid using:
  //   x[i][0-2] = location of i
  //   x[j][0-2] = location of j
  //   grain_com[j][0-2] = CoM of j's grain
  //   grain_quat[j][0-3] = quat of j's grain

  // Location of the node (atom) of i relative to the centre of mass (CoM) of j
  double delx = x[i][0] - grain_com[j][0];
  double dely = x[i][1] - grain_com[j][1];
  double delz = x[i][2] - grain_com[j][2];

  // Account for PBCs
  domain->minimum_image(FLERR, delx, dely, delz);

  // Apply quaternion rotation to move into local reference frame of grain j grid.
  // Here, grain_quat is local->global. Therefore, grain_quat_conj is global -> local.
  double dx[3] = {delx, dely, delz};
  double grain_quat_conj[4];

  MathExtra::qconjugate(grain_quat[j], grain_quat_conj);
  MathExtra::quatrotvec(grain_quat_conj, dx, x_local);

  double xlocal_copy[3];
  MathExtra::copy3(x_local, xlocal_copy);

  int ngrid[3];
  if (storage_mode == ARRAY && grid_style[jbody] == DISTRIBUTED) {
    // Translate local coordinates relative to lower corner of the node's grid
    MathExtra::sub3(x_local, dist_grid_min[j], x_local);
    ngrid[0] = subgrid_size[0];
    ngrid[1] = subgrid_size[1];
    ngrid[2] = subgrid_size[2];
  } else {
    // Translate local coordinates relative to lower corner of the grain's grid
    MathExtra::sub3(x_local, grid_min[jbody], x_local);
    ngrid[0] = grid_size[jbody][0];
    ngrid[1] = grid_size[jbody][1];
    ngrid[2] = grid_size[jbody][2];
  }

  // Normalise the coordinates to be in units of the number of grid cells.
  MathExtra::scale3(1.0 / grid_stride[jbody], x_local);

  int currentbin = int(x_local[0]) + int(x_local[1]) * ngrid[0] + int(x_local[2]) * ngrid[0] * ngrid[1];

  return currentbin;
}

/* ---------------------------------------------------------------------- */

int FixRigidLSDEM::check_watershed_bin(int currentbin, int j)
{
  int jbody = body[j];
  if (grid_style[jbody] == DISTRIBUTED ) {
    const int slot = watershed_slot(atom, comm, error, j);
    if (dist_ws_tables[slot].find(currentbin) != dist_ws_tables[slot].end())
      return 1;
  } else {
    int gj = grid_index[jbody];
    int ntj = node_index[j];
    if (global_ws_tables[gj][ntj].find(currentbin) != global_ws_tables[gj][ntj].end())
      return 1;
  }
  return 0;
}

/* ---------------------------------------------------------------------- */

double FixRigidLSDEM::get_ls_value_watershed(int i, int j, int currentbin, double *normal, double *x_local)
{
  int ngrid[3], ix[3];
  int jbody = body[j];

  ngrid[0] = grid_size[jbody][0];
  ngrid[1] = grid_size[jbody][1];
  ngrid[2] = grid_size[jbody][2];
  ix[0] = int(x_local[0]);
  ix[1] = int(x_local[1]);
  ix[2] = int(x_local[2]);

  int dim = domain->dimension;
  std::unordered_map<int, double> *mytable;
  std::unordered_map<int, double> *mybuffer;

  if (grid_style[jbody] == DISTRIBUTED) {
    const int slot = watershed_slot(atom, comm, error, j);
    mytable = &dist_ws_tables[slot];
    mybuffer = &dist_ws_buffers[slot];
  } else {
    int gj = grid_index[jbody];
    int ntj = node_index[j];
    mytable = &global_ws_tables[gj][ntj];
    mybuffer = &global_ws_buffers[gj][ntj];
  }

  // The watershed tables of both styles hold the values of the grid file, so they are compared
  //   with the stride of the grid file and scaled afterwards
  const double scale = grid_scale[jbody];
  double dist = interpolate_LS_watershed(dim, currentbin, mytable, mybuffer, ngrid, x_local, ix,
                                         normal, grid_stride[jbody] / scale);
  dist *= scale;

  // Rotate normal back to global coordinates, it is only used for a contact (dist < 0)
  double **grain_quat = atom->quat;
  if (dist < 0.0) MathExtra::quatrotvec(grain_quat[j], normal, normal);

  return dist;
}

/* ---------------------------------------------------------------------- */

double FixRigidLSDEM::get_ls_value_array(int i, int j, double *normal)
{
  int ngrid[3], ix[3];
  double x_local[3];
  int jbody = body[j];
  int currentbin = get_bin(i, j, x_local);

  if (grid_style[jbody] == DISTRIBUTED) {
    ngrid[0] = subgrid_size[0];
    ngrid[1] = subgrid_size[1];
    ngrid[2] = subgrid_size[2];
  } else {
    ngrid[0] = grid_size[jbody][0];
    ngrid[1] = grid_size[jbody][1];
    ngrid[2] = grid_size[jbody][2];
  }
  ix[0] = int(x_local[0]);
  ix[1] = int(x_local[1]);
  ix[2] = int(x_local[2]);

  double *mygrid;
  if (grid_style[jbody] == DISTRIBUTED) {
    mygrid = dist_grid_values[j];
  } else {
    mygrid = global_grids[grid_index[jbody]];
  }

  int dim = domain->dimension;
  // Global grids hold the values of the grid file, distributed ones the scaled values,
  //   the stride must be in the same units as the values
  const double scale = (grid_style[jbody] == GLOBAL) ? grid_scale[jbody] : 1.0;
  double jstride = grid_stride[jbody] / scale;
  double dist = interpolate_LS_array(dim, currentbin, mygrid, ngrid, x_local, ix, normal, jstride);
  dist *= scale;

  // Rotate normal back to global coordinates, it is only used for a contact (dist < 0)
  double **grain_quat = atom->quat;
  if (dist < 0.0) MathExtra::quatrotvec(grain_quat[j], normal, normal);

  return dist;
}

/* ----------------------------------------------------------------------
   grid of the grain of atom j as read by get_ls_value_array() or
   get_ls_value_watershed(), for a copy of the level sets on the device by pair ls/dem/kk
------------------------------------------------------------------------- */

void FixRigidLSDEM::get_grid_info(int j, GridInfo &g)
{
  int jbody = body[j];

  g.global = (grid_style[jbody] == GLOBAL) ? 1 : 0;
  g.stride = grid_stride[jbody];
  g.scale = grid_scale[jbody];
  g.ws_table = g.ws_buffer = nullptr;
  if (storage_mode == WATERSHED) {
    for (int k = 0; k < 3; k++) {
      g.ngrid[k] = grid_size[jbody][k];
      g.grid_min[k] = grid_min[jbody][k];
    }
    if (grid_style[jbody] == DISTRIBUTED) {
      g.ws_node = node_index[j];
      g.ws_file = gridfiles[jbody];
      const int slot = watershed_slot(atom, comm, error, j);
      g.ws_table = &dist_ws_tables[slot];
      g.ws_buffer = &dist_ws_buffers[slot];
    } else {
      g.ws_table = &global_ws_tables[grid_index[jbody]][node_index[j]];
      g.ws_buffer = &global_ws_buffers[grid_index[jbody]][node_index[j]];
    }
    g.values = nullptr;
    g.nvalues = 0;
    return;
  }
  if (grid_style[jbody] == DISTRIBUTED) {
    for (int k = 0; k < 3; k++) {
      g.ngrid[k] = subgrid_size[k];
      g.grid_min[k] = dist_grid_min[j][k];
    }
    g.values = dist_grid_values[j];
  } else {
    for (int k = 0; k < 3; k++) {
      g.ngrid[k] = grid_size[jbody][k];
      g.grid_min[k] = grid_min[jbody][k];
    }
    g.values = global_grids[grid_index[jbody]];
  }
  g.nvalues = g.ngrid[0] * g.ngrid[1] * g.ngrid[2];
}
