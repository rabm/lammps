// clang-format off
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

#include "fix_rigid_small_ls_dem.h"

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
#include "molecule.h"
#include "neighbor.h"
#include "pair_ls_dem.h"
#include "respa.h"
#include "rigid_const.h"
#include "tokenizer.h"
#include "update.h"
#include "variable.h"

#ifdef LMP_KOKKOS
#include "fix_rigid_small_kokkos.h"
#endif

#include <cmath>
#include <cfloat>
#include <cstring>
#include <map>
#include <unordered_map>
#include <utility>
#include <vector>

using namespace LAMMPS_NS;
using namespace FixConst;
using namespace MathConst;
using namespace RigidConst;
using namespace LSDEMExtra;

enum {GLOBAL, DISTRIBUTED};
enum {ARRAY, WATERSHED};
enum {RPARENT, RTAGMIN};

static constexpr double EPSILON_VOL_DIFF = 1.0e-6; // 0.0001%
static constexpr int MAX_ITERATIONS = 100; // For surface area integration
static constexpr int RECOMMENDED_MAX_NGRID = 1000; // For local node grid, 10x10x10

// Todo: should fix we have different instance of fix property/atom
//   for distributed memory when there are different cutoffs between
//   two types of grains?
// Todo: can create_atoms be used twice with two run commands?
// Todo: trim comment information after debugging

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

template <class Base>
FixRigidSmallLSDEMT<Base>::FixRigidSmallLSDEMT(LAMMPS *lmp, int narg, char **arg) :
  Base(lmp, narg, arg), bodyLS(nullptr), bodyownLS(nullptr), global_grids(nullptr),
  id_fix(nullptr), id_fix2(nullptr), quat_custom(nullptr), node_index(nullptr), atom_grid_style(nullptr)
{
  maxcut = -1;
  ls_read_flag = 0;
  restart_vel_flag = 0;
  this->restart_global = 1;
  global_flag = 0;
  distributed_flag = 0;
  storage_mode = ARRAY;
  nmax_distributed = 0;

  n_extra_attributes = 3;

  duplicate_data = 0;

  nmax_bodyLS = nmax_body;
  bodyLS = (BodyLS *) memory->smalloc(nmax_bodyLS * sizeof(BodyLS), "rigid/small/ls/dem:bodyls");
  memory->grow(bodyownLS, atom->nmax, "rigid/small/ls/dem:bodyownLS");
  for (int i = 0; i < nmax_bodyLS; i++)
    bodyLS[i].style = -1;

  // always write restart file
  restart_file = 1;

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

  // FixRigidSmall() calls grow_arrays() before this class is constructed,
  //   so allocate the remaining per-atom arrays here, before any exchange
  memory->grow(atom_grid_style, atom->nmax, "rigid/small/ls/dem:atom_grid_style");
  for (int i = 0; i < atom->nmax; i++) atom_grid_style[i] = -1;
  if (storage_mode == WATERSHED) {
    memory->grow(node_index, atom->nmax, "rigid/small/ls/dem:node_index");
    for (int i = 0; i < atom->nmax; i++) node_index[i] = -1;
  }

  // set bodyownLS for owned atoms
  int *mask = atom->mask;
  tagint *tag = atom->tag;
  nlocal_bodyLS = nghost_bodyLS = 0;
  for (int i = 0; i < atom->nlocal; i++)
    if ((mask[i] & groupbit) && (bodytag[i] == tag[i])) {
      bodyLS[nlocal_bodyLS].ilocal = i;
      bodyownLS[i] = nlocal_bodyLS++;
    } else bodyownLS[i] = -1;

  // bodysizeLS = sizeof(BodyLS) in doubles

  bodysizeLS = sizeof(BodyLS) / sizeof(double);
  if (bodysizeLS * sizeof(double) != sizeof(BodyLS)) bodysizeLS++;

  commflag_ls = PARENT;
  commflag_rev_ls = RPARENT;
  comm_forward += 1 + bodysizeLS;

  // watershed storage sends node data with ghost atoms,
  //   the callback is already registered by FixRigidSmall with ghost/multi

  if ((storage_mode == WATERSHED) && !comm_multi_flag)
    atom->add_callback(Atom::BORDER);

  if (langflag)
    error->all(FLERR, "Langevin thermostat not supported with fix rigid/small/ls/dem");

  // currently only call Base::setup_bodies_static() once
  //   need to think how to support this...
  reinitflag = 0;
}

/* ---------------------------------------------------------------------- */

template <class Base>
FixRigidSmallLSDEMT<Base>::~FixRigidSmallLSDEMT()
{
  // unregister the border callback this class added, FixRigidSmall removes its own

  if ((storage_mode == WATERSHED) && !comm_multi_flag && modify->get_fix_by_id(id))
    atom->delete_callback(id, Atom::BORDER);

  // delete extra property/atom fixes

  if (id_fix && modify->nfix) modify->delete_fix(id_fix);
  delete[] id_fix;
  if (id_fix2 && modify->nfix) modify->delete_fix(id_fix2);
  delete[] id_fix2;

  memory->sfree(bodyLS);
  memory->destroy(global_grids);

  memory->destroy(node_index);
  memory->destroy(atom_grid_style);

  memory->destroy(itensor_custom);
  memory->destroy(xcm_custom);
  memory->destroy(mass_custom);
  memory->destroy(quat_custom);
}

/* ---------------------------------------------------------------------- */

template <class Base>
int FixRigidSmallLSDEMT<Base>::setmask()
{
  int mask = Base::setmask();
  mask |= PRE_FORCE;
  return mask;
}

/* ---------------------------------------------------------------------- */

template <class Base>
void FixRigidSmallLSDEMT<Base>::post_constructor()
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

template <class Base>
void FixRigidSmallLSDEMT<Base>::init()
{
  Base::init();

  if (!atom->xcom_flag || !atom->omega_flag || !atom->quat_flag  || !atom->grid_index_flag)
    error->all(FLERR, "Pair ls/dem requires atom style ls/dem");

  // Check for other ls/dem fixes

  auto fixlist1 = modify->get_fix_by_style("rigid/ls/dem");
  auto fixlist2 = modify->get_fix_by_style("rigid/small/ls/dem");

  if (fixlist1.size() > 1)
    error->all(FLERR, "Must have no more than one instance of fix rigid/ls/dem");
  if (fixlist2.size() > 1)
    error->all(FLERR, "Must have no more than one instance of fix rigid/small/ls/dem");

  if (fixlist1.size() == 1) {
    auto fix_rigid = dynamic_cast<FixRigidLSDEM *>(fixlist1.front());
    if (storage_mode != fix_rigid->get_storage_model())
      error->all(FLERR, "Storage mode mismatch between fix rigid/ls/dem and fix rigid/small/ls/dem");
  }

  // Pair cutoff sets size of LS around nodes for distributed case
  auto *pair = dynamic_cast<PairLSDEM *>(force->pair_match("^ls/dem", 0));
  if (!pair) error->all(FLERR, "Fix rigid/small/ls/dem requires a single ls/dem pair style");
  maxcut = pair->maxcut;

  // Fix rigid/small ensures communication cutoff is large enough so that any owned atom in a body
  //   can reach the atom that owns the body, here, need to ensure this any ghost atom in a body
  extra_extent = maxcut;

  if (ls_read_flag) return;
  // set in setup_pre_neighbor()

  // per-body storage for LS-derived quantities is allocated in setup_pre_neighbor(), not here,
  //   because bodies can still migrate between init() and setup_pre_neighbor(),
  //   e.g. via fix balance in setup_pre_exchange() or comm->exchange() in Verlet::setup()

  // Create complete list of LS gridfile names and data
  //   run in init b/c need to calculate size for fix property/atom
  //   to set comm limits for distributed grid

  read_quat = 0;
  if (inpfile) {
    read_infile(0);
  } else {
    // each atom refers to the molecule template of its grain, which holds the level set
    //   grid file, but restart files do not store molecule templates

    int *mask = atom->mask;
    int bad = 0;
    for (int i = 0; i < atom->nlocal; i++) {
      if (!(mask[i] & groupbit)) continue;
      const int imol = atom->grid_index[i];
      if ((imol < 0) || (imol >= atom->nmolecule) || !atom->molecules[imol]->lsdemflag) bad = 1;
    }
    int anybad;
    MPI_Allreduce(&bad, &anybad, 1, MPI_INT, MPI_MAX, world);
    if (anybad)
      error->all(FLERR, "Fix rigid/small/ls/dem atoms refer to ls/dem molecule templates that are "
                 "not defined. Redefine molecules as in the original input or use an infile"); 

    Molecule *onemol;
    int *grid_index = atom->grid_index;
    std::string gridfile;
    LSData mydata;
    int set_size;
    for (int i = 0; i < atom->nmolecule; i++) {
      onemol = atom->molecules[i];
      if (!onemol->lsdemflag) continue;

      gridfile = onemol->grid_file;
      if (gridfile_data.find(gridfile) == gridfile_data.end()) {
        set_size = gridfile_data.size();
        gridfile_data[gridfile] = mydata;
        if (onemol->grid_style != DISTRIBUTED && onemol->grid_style != GLOBAL)
          error->all(FLERR, "Invalid ls/dem memory model {}", onemol->grid_style);
        gridfile_data[gridfile].style = onemol->grid_style;
        gridfile_data[gridfile].id = set_size;
        id_to_gridfile[set_size] = gridfile;
        gridfile_to_id[gridfile] = set_size;
      } else {
        if (gridfile_data[gridfile].style != onemol->grid_style)
          error->all(FLERR, "Grid file {} has two different memory styles across molecules", gridfile);
      }

      // the scales give the finest grid stride below, which sets the depth of the watershed
      //   and the size of the distributed grids, without them both were only two cells
      gridfile_data[gridfile].scales.push_back(onemol->grid_scale);

      if (onemol->grid_style == GLOBAL)
        global_flag = 1;
      else if (onemol->grid_style == DISTRIBUTED)
        distributed_flag = 1;
    }
  }

  // Read extra data from gridfile (stride, min, size)
  std::string gridfile;
  for (const auto& pair : gridfile_data) {
    gridfile = pair.first;
    read_gridfile(0, gridfile, nullptr);
  }

  LSData mydata;
  double scale;
  double min_stride = DBL_MAX;
  for (const auto& pair : gridfile_data) {
    gridfile = pair.first;
    mydata = pair.second;
    for (const double& scale : mydata.scales)
      min_stride = MIN(min_stride, mydata.stride * scale);
  }

  // All local grids sized on finest grid (fix property/atom requiresfixed-size containers)
  rcell = maxcut / min_stride + 2; // +1 for interpolation +1 for safety

  if (distributed_flag && storage_mode == ARRAY) {
    // todo try remove +1 and cast to int
    for (int a = 0; a < 3; a++) subgrid_size[a] = 2 * rcell + 1;
    if (domain->dimension == 2) subgrid_size[2] = 1;

    // room to forward the subgrid values + minima to ghosts in process_levelsets()
    comm_forward = MAX(comm_forward, subgrid_size[0] * subgrid_size[1] * subgrid_size[2] + 3);

    int tmp1, tmp2;
    index_grid_values = atom->find_custom("grid_values", tmp1, tmp2);
    index_grid_min = atom->find_custom("grid_min", tmp1, tmp2);

    if (index_grid_values == -1) {
      id_fix2 = utils::strdup(id + std::string("_FIX_PROP_ATOM_2"));
      int ntotal = subgrid_size[0] * subgrid_size[1] * subgrid_size[2];
      if (ntotal > RECOMMENDED_MAX_NGRID)
        error->warning(FLERR, "A large per-atom subgrid of size {}x{}x{} is being allocated for distributed level sets with a cutoff of {} and a min stride of {}", subgrid_size[0], subgrid_size[1], subgrid_size[2], maxcut, min_stride);
      modify->add_fix(fmt::format("{} all property/atom d2_grid_values {} d2_grid_min {} writedata no ghost yes", id_fix2, ntotal, 3));

      index_grid_values = atom->find_custom("grid_values", tmp1, tmp2);
      index_grid_min = atom->find_custom("grid_min", tmp1, tmp2);
    }
  }
}

/* ---------------------------------------------------------------------- */

template <class Base>
void FixRigidSmallLSDEMT<Base>::setup_pre_neighbor()
{
  if (!ls_read_flag) {
    // acquire ghost bodies via forward comm
    // set atom2body for ghost atoms via forward comm
    // set atom2body for other owned atoms via reset_atom2body()

    nghost_body = 0;
    commflag = FULL_BODY;
    comm->forward_comm(this);

    commflag_ls = FULL_BODY_LS;
    comm->forward_comm(this, 1 + bodysizeLS);
    commflag_ls = PARENT;

    reset_atom2body();

    // allocate storage for LS-derived quantities (used in FixRigidSmall::setup_pre_neighbor() except for quat)
    //   sized here since nlocal_body may have changed since init() due to migration during setup

    memory->destroy(itensor_custom);
    memory->destroy(xcm_custom);
    memory->destroy(mass_custom);
    memory->destroy(quat_custom);
    memory->create(itensor_custom, nlocal_body, 6, "rigid/small:itensor_custom");
    memory->create(xcm_custom, nlocal_body, 3, "rigid/small:xcm_custom");
    memory->create(mass_custom, nlocal_body, "rigid/small:mass_custom");
    memory->create(quat_custom, nlocal_body, 4, "rigid/small:quat_custom");

    // per-body infile values are read now that bodies are on their final owners
    if (inpfile) read_infile(1);

    // Copy data saved from infile or molecule file to local body structures
    //   This is the file id and scale for both, but also xcom for molecules
    if (inpfile) {
      copy_in_data_to_bodies();
    } else {
      copy_mol_data_to_bodies();
    }

    process_levelsets();
  }

  // call setup bodies again after infile data read (e.g. xcm) and LS grid values calculated (e.g. itensor)
  Base::setup_pre_neighbor();

  if (!ls_read_flag) {
    // extra calculations using values from parent

    int iatom;
    double quat_conj[4];
    for (int ibody = 0; ibody < nlocal_body; ibody++) {
      bodyLS[ibody].node_area /= body[ibody].natoms;

      // calculate relative rotation from inerital frame to LS grid
      //   assume all atoms in body have equivalent initial quaterions
      //   (user could incorrectly use diplace_atoms on subset)
      int iatom = body[ibody].ilocal;

      if (read_quat) {
        MathExtra::qconjugate(body[ibody].quat, quat_conj);
        MathExtra::quatquat(quat_conj, quat_custom[ibody], bodyLS[ibody].quatd2g);
      } else {
        MathExtra::qconjugate(body[ibody].quat, quat_conj);
        MathExtra::quatquat(quat_conj, atom->quat[iatom], bodyLS[ibody].quatd2g);
      }

      if (!inpfile && !restart_vel_flag) {
        // scale velocities by # of nodes unlike in rigid b/c nodal count is arbitrary
        //   but not after a restart, where the atoms already move with their bodies
        body[ibody].vcm[0] /= body[ibody].natoms;
        body[ibody].vcm[1] /= body[ibody].natoms;
        body[ibody].vcm[2] /= body[ibody].natoms;
        body[ibody].angmom[0] /= body[ibody].natoms;
        body[ibody].angmom[1] /= body[ibody].natoms;
        body[ibody].angmom[2] /= body[ibody].natoms;
      }
    }

    // replace existing ghost bodies with the updated values (e.g. node_area),
    //   otherwise ghosts are appended and atoms keep pointing to the outdated copies
    nghost_body = 0;
    commflag = FULL_BODY;
    comm->forward_comm(this);

    nghost_bodyLS = 0;
    commflag_ls = FULL_BODY_LS;
    comm->forward_comm(this, 1 + bodysizeLS);
    commflag_ls = PARENT;

    reset_atom2body();

    memory->destroy(itensor_custom);
    memory->destroy(xcm_custom);
    memory->destroy(mass_custom);
    memory->destroy(quat_custom);

    ls_read_flag = 1;
  }

  // Sanity check for agreement with parent
  int *mask = atom->mask;
  for (int i = 0; i < atom->nlocal + atom->nghost; i++)
    if ((mask[i] & groupbit) && (bodyown[i] != bodyownLS[i]))
      error->one(FLERR, "Different bodies detected, {} vs {}, for atom {}", bodyown[i], bodyownLS[i], atom->tag[i]);

  // can now clear meta data about LS grid files
  gridfile_data.clear();
}

/* ---------------------------------------------------------------------- */

template <class Base>
void FixRigidSmallLSDEMT<Base>::copy_mol_data_to_bodies()
{
  int *mask = atom->mask;
  int *grid_index = atom->grid_index;
  double **xcom = atom->xcom;
  Molecule *onemol;

  for (int i = 0; i < atom->nlocal; i++) {
    if (!(mask[i] & groupbit)) continue;
    if (bodyownLS[i] < 0) continue;
    onemol = atom->molecules[grid_index[i]];
    int ibody = atom2body[i];
    bodyLS[ibody].file_id = gridfile_to_id[onemol->grid_file];
    bodyLS[ibody].style = onemol->grid_style;
    bodyLS[ibody].grid_scale = onemol->grid_scale;
    mass_custom[ibody] = onemol->masstotal;

    // FixRigidSmall unwraps the atoms with their image flags, but after a restart xcom is
    //   the center of the body mapped into the box, so use its image closest to this atom
    double unwrap[3], del[3];
    domain->unmap(atom->x[i], atom->image[i], unwrap);
    MathExtra::sub3(xcom[i], unwrap, del);
    domain->minimum_image(FLERR, del);
    MathExtra::add3(unwrap, del, xcm_custom[ibody]);
  }
}

/* ---------------------------------------------------------------------- */

template <class Base>
void FixRigidSmallLSDEMT<Base>::copy_in_data_to_bodies()
{
  tagint myid;
  int *mask = atom->mask;
  tagint *molecule = atom->molecule;

  for (int i = 0; i < atom->nlocal; i++) {
    if (!(mask[i] & groupbit)) continue;
    if (bodyown[i] < 0) continue;

    myid = molecule[i];
    int ibody = atom2body[i];

    for (const auto &pair : gridfile_data) {
      const auto &data = pair.second;

      for (int j = 0; j < data.bodies.size(); j++) {
        if (data.bodies[j] == myid) {
          bodyLS[ibody].file_id = data.id;
          bodyLS[ibody].style = data.style;
          bodyLS[ibody].grid_scale = data.scales[j];
        }
      }
    }
  }
}

/* ---------------------------------------------------------------------- */

template <class Base>
void FixRigidSmallLSDEMT<Base>::calculate_xcom()
{
  // copied from setup_static_bodies()

  // compute mass & center-of-mass of each rigid body

  int ibody, i;
  int nlocal = atom->nlocal;

  double *mass = atom->mass;
  double *rmass = atom->rmass;
  double **x = atom->x;
  int *type = atom->type;
  int *mask = atom->mask;

  double *xcm;
  double *xgc;

  for (ibody = 0; ibody < nlocal_body + nghost_body; ibody++) {
    xcm = body[ibody].xcm;
    xgc = body[ibody].xgc;
    xcm[0] = xcm[1] = xcm[2] = 0.0;
    xgc[0] = xgc[1] = xgc[2] = 0.0;
    body[ibody].mass = 0.0;
    body[ibody].natoms = 0;
  }

  double unwrap[3];
  double massone;

  for (i = 0; i < nlocal; i++) {
    if (!(mask[i] & groupbit)) continue;
    if (atom2body[i] < 0) continue;
    Body *b = &body[atom2body[i]];

    if (rmass) massone = rmass[i];
    else massone = mass[type[i]];

    domain->unmap(x[i],xcmimage[i],unwrap);
    xcm = b->xcm;
    xgc = b->xgc;
    xcm[0] += unwrap[0] * massone;
    xcm[1] += unwrap[1] * massone;
    xcm[2] += unwrap[2] * massone;
    xgc[0] += unwrap[0];
    xgc[1] += unwrap[1];
    xgc[2] += unwrap[2];
    b->mass += massone;
    b->natoms++;
  }

  // reverse communicate xcm, mass of all bodies

  commflag = XCM_MASS;
  comm->reverse_comm(this,8);

  for (ibody = 0; ibody < nlocal_body; ibody++) {
    xcm = body[ibody].xcm;
    xgc = body[ibody].xgc;
    xcm[0] /= body[ibody].mass;
    xcm[1] /= body[ibody].mass;
    xcm[2] /= body[ibody].mass;
    xgc[0] /= body[ibody].natoms;
    xgc[1] /= body[ibody].natoms;
    xgc[2] /= body[ibody].natoms;

    // overwrite xcm if alternate defined
    if (xcm_custom) {
      xcm[0] = xcm_custom[ibody][0];
      xcm[1] = xcm_custom[ibody][1];
      xcm[2] = xcm_custom[ibody][2];
    }

    if (mass_custom)
      body[ibody].mass = mass_custom[ibody];
  }

  // forward communicate xcm, mass to all ghosts
  commflag = INITIAL;
  comm->forward_comm(this);
}

/* ---------------------------------------------------------------------- */

template <class Base>
void FixRigidSmallLSDEMT<Base>::process_levelsets()
{
  int ibody, i, a;
  int dimension = domain->dimension;

  double **quat_atom = atom->quat;
  double **x = atom->x;
  int *touch_id = atom->ivector[index_ls_dem_touch_id];
  int *grid_index = atom->grid_index;

  tagint *molecule = atom->molecule;
  double **xcom = atom->xcom;
  LSData mydata;

  // -------------------------------- //
  // Calc memory info for level sets  //
  // -------------------------------- //

  // Find max grid size and location+size of all globally stored grids
  int *grid_size_flat;
  memory->create(grid_size_flat, nbody, "rigid/ls/dem:grid_size_flat");

  std::string gridfile;
  int size_tmp;
  n_global_grids = max_grid_size_flat = 0;
  for (const auto& pair : gridfile_data) {
    gridfile = pair.first;

    size_tmp = gridfile_data[gridfile].grid_size[0];
    size_tmp *= gridfile_data[gridfile].grid_size[1];
    size_tmp *= gridfile_data[gridfile].grid_size[2];
    max_grid_size_flat = MAX(max_grid_size_flat, size_tmp);

    if (gridfile_data[gridfile].style == GLOBAL) {
      gridfile_data[gridfile].grid_index = n_global_grids;
      grid_size_flat[n_global_grids] = size_tmp;
      n_global_grids += 1;
    } else {
      gridfile_data[gridfile].grid_index = -1;
    }
  }

  // ------------------------------- //
  // Copy data to body + bodyLS      //
  // ------------------------------- //

  int *mask = atom->mask;
  tagint *tag = atom->tag;
  // mark no contact for preexisting atoms (new atoms are set in set_arrays())
  //   this runs in setup_pre_neighbor(), after comm->borders() already copied the
  //   zero-initialized values to the ghosts, so the ghosts must be set here as well
  for (i = 0; i < atom->nlocal + atom->nghost; i++)
    if (mask[i] & groupbit)
      touch_id[i] = -1;

  // Copy gridfile extra data to bodyLS structure
  for (i = 0; i < nmax_bodyLS; i++)
    bodyLS[i].tagmin = MAXTAGINT;

  for (int i = 0; i < atom->nlocal; i++) {
    if (!(mask[i] & groupbit)) continue;
    ibody = atom2body[i];
    if (ibody >= 0)
      if (tag[i] < bodyLS[ibody].tagmin)
        bodyLS[ibody].tagmin = tag[i];
    if (bodyown[i] < 0) continue;
    mydata = gridfile_data[id_to_gridfile[bodyLS[ibody].file_id]];
    bodyLS[ibody].grid_index = mydata.grid_index;
    bodyLS[ibody].style = mydata.style;
    bodyLS[ibody].grid_stride = mydata.stride;
  }

  commflag_rev_ls = RTAGMIN;
  comm->reverse_comm(this, 1);
  commflag_rev_ls = RPARENT;

  // Send to ghosts
  nghost_bodyLS = 0;
  commflag_ls = FULL_BODY_LS;
  comm->forward_comm(this, 1 + bodysizeLS);
  commflag_ls = PARENT;

  // ------------------------------- //
  // Read + process LS grid data     //
  // ------------------------------- //

  double *temp_grid_values;
  memory->create(temp_grid_values, max_grid_size_flat, "rigid/small/lsdem:temp_grid_values");

  int *global_node_bins = nullptr;
  int nmax_node_bins = -1;

  double **grid_values, **grid_min_local;
  int nlocal = atom->nlocal;
  if (distributed_flag && storage_mode == ARRAY) {
    grid_values = atom->darray[index_grid_values];
    grid_min_local = atom->darray[index_grid_min];
  }

  if (global_flag) {
    if (n_global_grids == 0)
      error->all(FLERR, "No global grids defined but global_flag set");

    if (storage_mode == WATERSHED) {
      global_ws_tables.resize(n_global_grids);
      global_ws_buffers.resize(n_global_grids);
    } else {
      memory->create_ragged(global_grids, n_global_grids, grid_size_flat, "rigid/small/ls/dem:global_grids");
      global_grid_size_flat.assign(grid_size_flat, grid_size_flat + n_global_grids);
    }
  }

  if (distributed_flag) {
    if (storage_mode == WATERSHED) {
      dist_ws_tables.resize(nlocal);
      dist_ws_buffers.resize(nlocal);
    }
  }

  grow_arrays(atom->nmax);

  // --------------------------------- //
  // If watershed, calculate node type //
  // --------------------------------- //

  std::vector <std::set <int>> node_bins;
  std::vector <std::set <int>> node_buffer_bins;
  if (storage_mode == WATERSHED) {
    for (i = 0; i < atom->nmax; i++)
      node_index[i] = -1;

    // This does not compress atom tags, so for best performance
    //   all atoms in a body should have sequential tags
    tagint max_node_index = -1;
    for (i = 0; i < nlocal; i++) {
      if (!(mask[i] & groupbit)) continue;
      ibody = atom2body[i];
      if ((ibody < 0) || (ibody >= nlocal_bodyLS + nghost_bodyLS)) continue;
      // the difference of two tags is a tagint, check it fits the int node index
      const tagint inode = tag[i] - bodyLS[ibody].tagmin;
      if ((inode < 0) || (inode > MAXSMALLINT))
        error->one(FLERR,
                   "Node index {} of atom {} on body {} with smallest atom ID {} is out of range, "
                   "the atom IDs of each body should be consecutive",
                   inode, tag[i], ibody, bodyLS[ibody].tagmin);
      node_index[i] = (int) inode;
      max_node_index = MAX(max_node_index, inode);
    }

    MPI_Allreduce(MPI_IN_PLACE, &max_node_index, 1, MPI_LMP_TAGINT, MPI_MAX, world);

    node_bins.resize(max_node_index + 1);
    node_buffer_bins.resize(max_node_index + 1);
  }

  // ------------------------------ //
  // Read and store level sets      //
  // ------------------------------ //

  // The size, minimum corner, and stride of the grid of each body only depend on the header,
  //   so they are set for all bodies before reading files -> sent to ghost bodies

  for (ibody = 0; ibody < nlocal_bodyLS; ibody++) {
    LSData &bodydata = gridfile_data[id_to_gridfile[bodyLS[ibody].file_id]];
    set_grid_geometry(ibody, bodydata.grid_size, bodydata.grid_min);
  }

  // Manually calculate & communicate xcom before static_bodies() called
  //   Needed to map nodes to bins, may not be necessary for all combinations of options

  calculate_xcom();
  nghost_bodyLS = 0;
  commflag_ls = FULL_BODY_LS;
  comm->forward_comm(this, 1 + bodysizeLS);
  commflag_ls = PARENT;

  // List the local bodies and the local atoms using each grid file once,
  //   so the loop over grid files does not search all bodies and atoms for every file

  std::map<int, std::vector<int>> file_bodies, file_atoms;
  for (ibody = 0; ibody < nlocal_bodyLS; ibody++)
    file_bodies[bodyLS[ibody].file_id].push_back(ibody);
  for (i = 0; i < nlocal; i++) {
    if (!(mask[i] & groupbit)) continue;
    ibody = atom2body[i];
    if (ibody < 0) continue;
    file_atoms[bodyLS[ibody].file_id].push_back(i);
  }
  const std::vector<int> no_items;

  double dx[3], gmin[3];
  int error_code, error_code_global, nx[3];
  for (const auto& pair : gridfile_data) {
    gridfile = pair.first;

    auto found_bodies = file_bodies.find(pair.second.id);
    const std::vector<int> &my_bodies =
        (found_bodies == file_bodies.end()) ? no_items : found_bodies->second;
    auto found_atoms = file_atoms.find(pair.second.id);
    const std::vector<int> &my_atoms =
        (found_atoms == file_atoms.end()) ? no_items : found_atoms->second;

    read_gridfile(1, gridfile, temp_grid_values);
    const auto &shape = pair.second;
    const double radius = full_grid_bound(shape.grid_size, shape.grid_min, shape.stride,
                                          temp_grid_values);

    // Compute grain properties (volume, area, inertia...) for each body using this grid

    for (int ibody : my_bodies) {
      bodyLS[ibody].grid_radius = radius < 0.0 ? radius : radius * bodyLS[ibody].grid_scale;
      compute_grain_properties(ibody, gridfile_data[gridfile].grid_size, gridfile_data[gridfile].grid_min,
                               gridfile_data[gridfile].stride, temp_grid_values);
    }

    const int index_global_grid = gridfile_data[gridfile].grid_index;
    if (storage_mode == ARRAY) {
      if (index_global_grid >= 0) {
        for (int n = 0; n < grid_size_flat[index_global_grid]; n++)
          // Unscaled values (and min) stored globally to avoid duplicating memory
          global_grids[index_global_grid][n] = temp_grid_values[n];
      } else {
        int max_error = -1;
        for (int i : my_atoms) {
          ibody = atom2body[i];

          MathExtra::sub3(x[i], body[ibody].xcm, dx);
          domain->minimum_image(FLERR, dx[0], dx[1], dx[2]);

          // Calculate local grid values and minima
          error_code = store_dist_array(i, dimension, bodyLS[ibody].grid_size, subgrid_size, bodyLS[ibody].grid_stride, bodyLS[ibody].grid_scale,
                                         rcell, dx, bodyLS[ibody].grid_min, quat_atom[i], temp_grid_values, grid_min_local[i], grid_values[i]);
          max_error = MAX(max_error, error_code);
          if (error_code == -1)
            error->one(FLERR, "Unexpected out of bounds error in distributed level set creation, atom {}", atom->tag[i]);
        }

        MPI_Allreduce(MPI_IN_PLACE, &max_error, 1, MPI_INT, MPI_MAX, world);
        if (max_error && comm->me == 0)
          error->warning(FLERR, "Level set of body file {} does not include a large enough buffer for the distributed grid cutoff\n "
            "Local grid padded with BIG values\n", gridfile);

      }
    } else {
      // Calculate watershed and temporarily store peratom data

      // Among all bodies with the same file, pick the one with the smallest id
      tagint target_body = MAXTAGINT;
      for (int ibody : my_bodies)
        target_body = MIN(target_body, tag[body[ibody].ilocal]);
      MPI_Allreduce(MPI_IN_PLACE, &target_body, 1, MPI_LMP_TAGINT, MPI_MIN, world);

      // Then, calculate the max node index needed for this gridfile
      tagint max_node_index = -1;
      for (int i : my_atoms) {
        if (bodytag[i] != target_body) continue;

        max_node_index = MAX(max_node_index, node_index[i]);
      }
      max_node_index += 1; // zero indexed
      MPI_Allreduce(MPI_IN_PLACE, &max_node_index, 1, MPI_LMP_TAGINT, MPI_MAX, world);

      // global_node_bins is indexed by node index, so it needs one entry per node
      if (max_node_index > nmax_node_bins) {
        nmax_node_bins = max_node_index;
        memory->grow(global_node_bins, nmax_node_bins, "rigid/small/ls/dem:global_node_bins");
      }

      int nx = gridfile_data[gridfile].grid_size[0];
      int ny = gridfile_data[gridfile].grid_size[1];
      int nz = gridfile_data[gridfile].grid_size[2];
      int nbin = nx * ny * nz;

      // Next find the bins which contain nodes

      int currentbin, ix[3];
      double x_local[3], quat_conj[4];
      for (int k = 0; k < max_node_index; k ++)
        global_node_bins[k] = -1;

      // Check if this processor owns any nodes in that body
      for (int i : my_atoms) {
        if (bodytag[i] != target_body) continue;

        ibody = atom2body[i];
        MathExtra::sub3(x[i], body[ibody].xcm, dx);
        domain->minimum_image(FLERR, dx[0], dx[1], dx[2]);
        MathExtra::qconjugate(quat_atom[i], quat_conj);
        MathExtra::quatrotvec(quat_conj, dx, x_local);
        MathExtra::sub3(x_local, bodyLS[ibody].grid_min, x_local);
        MathExtra::scale3(1.0 / bodyLS[ibody].grid_stride, x_local);

        ix[0] = static_cast<int>(floor(x_local[0]));
        ix[1] = static_cast<int>(floor(x_local[1]));
        ix[2] = static_cast<int>(floor(x_local[2]));

        // a node outside the grid has no bin, its index would point outside the grid tables
        if ((ix[0] < 0) || (ix[0] >= nx) || (ix[1] < 0) || (ix[1] >= ny) || (ix[2] < 0) || (ix[2] >= nz))
          error->one(FLERR, "Atom {} on body {} lies outside the level set grid of its body", atom->tag[i], ibody);

        currentbin = ix[0] + ix[1] * nx + ix[2] * nx * ny;

        if (global_node_bins[node_index[i]] != -1)
          error->one(FLERR, "Second copy of node {} detected for atom {} on body {}, tag {}", node_index[i], atom->tag[i], ibody, bodytag[i]);
        global_node_bins[node_index[i]] = currentbin;
      }

      MPI_Allreduce(MPI_IN_PLACE, global_node_bins, max_node_index, MPI_INT, MPI_MAX, world);

      // Now, run watershed operation
      int j, ns, newbin, current_walker;
      int max_bins_per_node = -1;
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
                if (temp_grid_values[newbin] > ws_outer(dimension) * gridfile_data[gridfile].stride) continue;
                // rcell is a number of cells, the level set values are distances in the grid file
                if (temp_grid_values[newbin] < -rcell * gridfile_data[gridfile].stride) continue;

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
          if (global_node_bins[i] < 0) continue; // skip if unused node slot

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
        if (global_node_bins[i] < 0) continue; // skip if unused node slot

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
                if (bin_owners[newbin] != i) {
                  node_buffer_bins[i].insert(newbin);
                }
              }
            }
          }
        }
      }

      // Relocate bins to global per-grain/node-type storage
      if (index_global_grid >= 0) {
        global_ws_tables[index_global_grid].resize(max_node_index);
        global_ws_buffers[index_global_grid].resize(max_node_index);

        for (i = 0; i < max_node_index; i++) {
          for (auto bin : node_bins[i])
            global_ws_tables[index_global_grid][i].insert(std::make_pair(bin, temp_grid_values[bin]));
          for (auto bin : node_buffer_bins[i])
            global_ws_buffers[index_global_grid][i].insert(std::make_pair(bin, temp_grid_values[bin]));
        }
      } else {
        int ni, size_sum;
        for (int i : my_atoms) {
          ni = node_index[i];
          size_sum = (int) (node_bins[ni].size() + node_buffer_bins[ni].size());
          max_bins_per_node = MAX(max_bins_per_node, size_sum);

          for (auto bin : node_bins[ni])
            dist_ws_tables[i].insert(std::make_pair(bin, temp_grid_values[bin]));
          for (auto bin : node_buffer_bins[ni])
            dist_ws_buffers[i].insert(std::make_pair(bin, temp_grid_values[bin]));
        }
      }
    }
  }

  // send the grain properties computed above (volume, area...) to the ghost bodies
  nghost_bodyLS = 0;
  commflag_ls = FULL_BODY_LS;
  comm->forward_comm(this, 1 + bodysizeLS);
  commflag_ls = PARENT;

  if (duplicate_data && global_flag)
    duplicate_global_grids(grid_size_flat);

  memory->destroy(temp_grid_values);
  memory->destroy(global_node_bins);
  memory->destroy(grid_size_flat);

  // ------------------------------ //
  // Set communication variables    //
  // ------------------------------ //

  // pack_exchange/unpack_exchange always pack an own-body flag, and (for
  // atoms that own a rigid body) the BodyLS struct (1 + bodysizeLS doubles),
  // regardless of storage_mode or distributed_flag.
  maxexchange = 2 + bodysizeLS;

  if (storage_mode == WATERSHED) {
    comm_border = comm_multi_flag ? 1 : 0; // body ID from FixRigidSmall for ghost/multi
    comm_border += 2; // node index
    maxexchange += 1; // node index
    if (distributed_flag) {
      int max_nbins = 0;
      for (i = 0; i < nlocal; i++)
        if (mask[i] & groupbit)
          max_nbins = MAX(max_nbins, int(dist_ws_tables[i].size()) + int(dist_ws_buffers[i].size()));
      MPI_Allreduce(&max_nbins, &nmax_distributed, 1, MPI_INT, MPI_MAX, world);

      maxexchange += 3 + 2 * nmax_distributed; // +2 for # of owned & buffer bins, +1 for dist flag
      comm_border += 3 + 2 * nmax_distributed; // +2 x # bins for bin, value pairs
    }
  }

  // Copy atom_grid_style from BodyLS for communication

  for (int i = 0; i < nlocal; i++) {
    atom_grid_style[i] = -1;
    if (!(mask[i] & groupbit)) continue;
    ibody = atom2body[i];
    if (ibody >= 0)
      atom_grid_style[i] = bodyLS[ibody].style;
  }

  // Push to existing ghosts, will later update with border calls
  commflag_ls = PROCESS_GS;
  comm->forward_comm(this, 1);
  commflag_ls = PARENT;

  // resize buffers as necessary
  comm->init();

  // Ghost node indices and watershed bins were set by the setup borders() call before
  //   they were calculated above, push them to existing ghosts. Later border calls update new ghosts
  // The forward comm buffers keep their size until the next borders() call, so the bins of
  //   distributed watershed nodes are sent in chunks that fit in this fix's forward comm size
  if (storage_mode == WATERSHED) {
    ws_chunk_size = MAX((comm_forward - 4) / 2, 1);
    int nchunk = 1;
    if (distributed_flag) nchunk = MAX((nmax_distributed + ws_chunk_size - 1) / ws_chunk_size, 1);
    if (distributed_flag) {
      const int nall = atom->nlocal + atom->nghost;
      ws_flat.assign(nall, {});
      ws_ntable.assign(nall, 0);
      for (i = 0; i < nlocal; i++) {
        if (atom_grid_style[i] != DISTRIBUTED) continue;
        ws_ntable[i] = dist_ws_tables[i].size();
        ws_flat[i].assign(dist_ws_tables[i].begin(), dist_ws_tables[i].end());
        ws_flat[i].insert(ws_flat[i].end(), dist_ws_buffers[i].begin(), dist_ws_buffers[i].end());
      }
    }
    commflag_ls = WATERSHED_LS;
    for (ws_chunk = 0; ws_chunk < nchunk; ws_chunk++)
      comm->forward_comm(this, 4 + 2 * ws_chunk_size);
    commflag_ls = PARENT;
    std::vector<std::vector<std::pair<int, double>>>().swap(ws_flat);
    std::vector<std::size_t>().swap(ws_ntable);
  }

  // Ghost subgrids were already set by the setup borders() call before values were
  //   calculated above, push them to existing ghosts. Later border calls update new ghosts
  if (distributed_flag && (storage_mode == ARRAY)) {
    commflag_ls = SUBGRID_LS;
    comm->forward_comm(this, subgrid_size[0] * subgrid_size[1] * subgrid_size[2] + 3);
    commflag_ls = PARENT;
  }
}

/* ----------------------------------------------------------------------
   for debugging/benchmarking only: duplicate the global level-set storage
   so that every GLOBAL-style rigid body gets its own copy of the data,
   rather than having bodies that share a grid file share one global instance
------------------------------------------------------------------------- */

template <class Base>
void FixRigidSmallLSDEMT<Base>::duplicate_global_grids(int *grid_size_flat)
{
  std::vector<int> local_old_index;
  for (int ibody = 0; ibody < nlocal_bodyLS; ibody++)
    if (bodyLS[ibody].style == GLOBAL)
      local_old_index.push_back(bodyLS[ibody].grid_index);

  const int nprocs = comm->nprocs;
  const int nlocal_global = local_old_index.size();
  std::vector<int> recvcounts(nprocs), displs(nprocs);
  MPI_Allgather(&nlocal_global, 1, MPI_INT, recvcounts.data(), 1, MPI_INT, world);

  int ntotal = 0;
  for (int iproc = 0; iproc < nprocs; iproc++) {
    displs[iproc] = ntotal;
    ntotal += recvcounts[iproc];
  }
  if (ntotal == 0) return;

  std::vector<int> all_old_index(ntotal);
  MPI_Allgatherv(local_old_index.data(), nlocal_global, MPI_INT, all_old_index.data(),
                 recvcounts.data(), displs.data(), MPI_INT, world);

  const int offset = displs[comm->me];
  int n = 0;
  for (int ibody = 0; ibody < nlocal_bodyLS; ibody++)
    if (bodyLS[ibody].style == GLOBAL)
      bodyLS[ibody].grid_index = offset + (n++);

  if (storage_mode == ARRAY) {
    std::vector<int> new_grid_size_flat(ntotal);
    for (int k = 0; k < ntotal; k++)
      new_grid_size_flat[k] = grid_size_flat[all_old_index[k]];

    double **new_global_grids = nullptr;
    memory->create_ragged(new_global_grids, ntotal, new_grid_size_flat.data(),
                          "rigid/small/ls/dem:global_grids");
    for (int k = 0; k < ntotal; k++)
      memcpy(new_global_grids[k], global_grids[all_old_index[k]],
             (size_t) new_grid_size_flat[k] * sizeof(double));

    memory->destroy(global_grids);
    global_grids = new_global_grids;
    global_grid_size_flat.swap(new_grid_size_flat);
  } else {
    std::vector<std::vector<std::unordered_map<int, double>>> new_tables(ntotal), new_buffers(ntotal);
    for (int k = 0; k < ntotal; k++) {
      new_tables[k] = global_ws_tables[all_old_index[k]];
      new_buffers[k] = global_ws_buffers[all_old_index[k]];
    }
    global_ws_tables.swap(new_tables);
    global_ws_buffers.swap(new_buffers);
  }

  n_global_grids = ntotal;
}

/* ---------------------------------------------------------------------- */

template <class Base>
void FixRigidSmallLSDEMT<Base>::setup_pre_force(int vflag)
{
  // the grain center, orientation, and spin of each atom are otherwise only set in
  //   initial_integrate(), so the forces of the setup and the contact candidates of
  //   the pair style from the neighbor list build of the setup would use values
  //   from the data file (where they are zero) or from before the last run
  // omega is only computed from angmom in FixRigidSmall::setup(), after the setup forces

  for (int ibody = 0; ibody < nlocal_body + nghost_body; ibody++) {
    Body *b = &body[ibody];
    MathExtra::angmom_to_omega(b->angmom, b->ex_space, b->ey_space, b->ez_space, b->inertia,
                               b->omega);
  }
  set_atom_grain_data();

  pre_force(vflag);
}

/* ---------------------------------------------------------------------- */

template <class Base>
void FixRigidSmallLSDEMT<Base>::pre_force(int vflag)
{
  commflag_ls = PREFORCE_LS;
  comm->forward_comm(this, 11);
  commflag_ls = PARENT;

  reset_atom2body_ghost();
}

/* ----------------------------------------------------------------------
   reset atom2body for all ghost atoms possible, namely those  which
   the atom that owns the grid is also a ghost/owned
   otherwise leave atom2body at -1
   will error in pair if this atom needed
   comm cutoff must be at least 1/2 of longest body, can this be relaxed?
------------------------------------------------------------------------- */

template <class Base>
void FixRigidSmallLSDEMT<Base>::reset_atom2body_ghost()
{
  int iowner;

  // iowner = index of atom that owns the body that atom I is in

  int nlocal = atom->nlocal;
  int nghost = atom->nghost;
  int *mask = atom->mask;
  for (int i = nlocal; i < nlocal + nghost; i++) {
    if (!(atom->mask[i] & groupbit)) continue;
    atom2body[i] = -1;
    if (bodytag[i]) {
      iowner = atom->map(bodytag[i]);
      if (iowner != -1)
        atom2body[i] = bodyown[iowner];
    }
  }
}

/* ---------------------------------------------------------------------- */

template <class Base>
void FixRigidSmallLSDEMT<Base>::initial_integrate(int vflag)
{
  Base::initial_integrate(vflag);

  // communicate quatd2g
  commflag_ls = INITIAL_LS;
  comm->forward_comm(this, 4);
  commflag_ls = PARENT;

  set_atom_grain_data();
}

/* ----------------------------------------------------------------------
   copy the center, orientation (relative to the LS grid), and spin of
   the body of each owned atom to the atom, ghosts get them in pre_force()
------------------------------------------------------------------------- */

template <class Base>
void FixRigidSmallLSDEMT<Base>::set_atom_grain_data()
{
  int *mask = atom->mask;
  double **grain_com = atom->xcom;
  double **grain_quat = atom->quat;
  double **grain_omega = atom->omega;

  int ibody;
  for (int i = 0; i < atom->nlocal; i++) {
    if (!(mask[i] & groupbit)) continue;
    ibody = atom2body[i];

    if (ibody < 0)
      error->one(FLERR, "Bad body index for atom {}", atom->tag[i]);
    Body *b = &body[ibody];

    grain_com[i][0] = b->xcm[0];
    grain_com[i][1] = b->xcm[1];
    grain_com[i][2] = b->xcm[2];

    // calculate rotation from current orientation to LS grid
    MathExtra::quatquat(b->quat, bodyLS[ibody].quatd2g, grain_quat[i]);

    grain_omega[i][0] = b->omega[0];
    grain_omega[i][1] = b->omega[1];
    grain_omega[i][2] = b->omega[2];
  }
}

/* ---------------------------------------------------------------------- */

template <class Base>
void FixRigidSmallLSDEMT<Base>::pre_neighbor()
{
  Base::pre_neighbor();

  nghost_bodyLS = 0;
  commflag_ls = FULL_BODY_LS;
  comm->forward_comm(this, 1 + bodysizeLS);
  commflag_ls = PARENT;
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

template <class Base>
void FixRigidSmallLSDEMT<Base>::compute_forces_and_torques()
{
  int i, ibody;

  // sum over atoms to get force and torque on rigid body

  int *mask = atom->mask;
  double **x = atom->x;
  double **f = atom->f;
  double **torque = atom->torque;
  int nlocal = atom->nlocal;
  double *fcm,*tcm;

  for (ibody = 0; ibody < nlocal_bodyLS + nghost_bodyLS; ibody++) {
    fcm = body[ibody].fcm;
    fcm[0] = fcm[1] = fcm[2] = 0.0;
    tcm = body[ibody].torque;
    tcm[0] = tcm[1] = tcm[2] = 0.0;
  }

  for (i = 0; i < nlocal; i++) {
    if (!(mask[i] & groupbit)) continue;
    if (atom2body[i] < 0) continue;
    Body *b = &body[atom2body[i]];

    fcm = b->fcm;
    fcm[0] += f[i][0];
    fcm[1] += f[i][1];
    fcm[2] += f[i][2];

    tcm = b->torque;
    tcm[0] += torque[i][0];
    tcm[1] += torque[i][1];
    tcm[2] += torque[i][2];
  }

  // subtract gravity forces from any atoms

  if (id_gravity) {
    int *type = atom->type;
    int *mask = atom->mask;
    double *rmass = atom->rmass;
    double *mass = atom->mass;
    double massone;
    for (i = 0; i < nlocal; i++) {
      if (!(mask[i] & groupbit)) continue;
      if (!(mask[i] & grav_group_bit)) continue;
      if (atom2body[i] < 0) continue;
      Body *b = &body[atom2body[i]];

      fcm = b->fcm;

      if (rmass)
        massone = rmass[i];
      else
        massone = mass[type[i]];

      fcm[0] -= gvec[0] * massone;
      fcm[1] -= gvec[1] * massone;
      fcm[2] -= gvec[2] * massone;
    }
  }

  // reverse communicate fcm, torque of all bodies

  commflag = FORCE_TORQUE;
  comm->reverse_comm(this, 6);

  // add gravity force to COM of each body

  if (id_gravity) {
    double mass;
    int *mask = atom->mask;
    for (ibody = 0; ibody < nlocal_bodyLS; ibody++) {
      i = body[ibody].ilocal;
      if (!(mask[i] & grav_group_bit)) continue;

      mass = body[ibody].mass;
      fcm = body[ibody].fcm;
      fcm[0] += gvec[0] * mass;
      fcm[1] += gvec[1] * mass;
      fcm[2] += gvec[2] * mass;
    }
  }
}

/* ----------------------------------------------------------------------
   allocate local atom-based arrays
------------------------------------------------------------------------- */

template <class Base>
void FixRigidSmallLSDEMT<Base>::grow_arrays(int nmax)
{
  Base::grow_arrays(nmax);
  memory->grow(bodyownLS, nmax, "rigid/small/ls/dem:bodyownLS");
  memory->grow(atom_grid_style, nmax, "rigid/small/ls/dem:atom_grid_style");

  if (storage_mode == WATERSHED) {
    memory->grow(node_index, nmax, "rigid/small/ls/dem:node_index");
    if (distributed_flag) {
      dist_ws_tables.resize(nmax);
      dist_ws_buffers.resize(nmax);
    }
  }
}

/* ----------------------------------------------------------------------
   copy values within local atom-based arrays
------------------------------------------------------------------------- */

template <class Base>
void FixRigidSmallLSDEMT<Base>::copy_arrays(int i, int j, int delflag)
{
  Base::copy_arrays(i, j, delflag);

  // if deleting atom J via delflag and J owns a body, then delete it

  if (delflag && bodyownLS[j] >= 0) {
    bodyownLS[bodyLS[nlocal_bodyLS - 1].ilocal] = bodyownLS[j];
    memcpy(&bodyLS[bodyownLS[j]], &bodyLS[nlocal_bodyLS - 1], sizeof(BodyLS));
    nlocal_bodyLS--;
  }

  // if atom I owns a body, reset I's body.ilocal to loc J
  // do NOT do this if self-copy (I=J) since I's body is already deleted

  if (bodyownLS[i] >= 0 && i != j) bodyLS[bodyownLS[i]].ilocal = j;
  bodyownLS[j] = bodyownLS[i];

  if (!ls_read_flag) return; // if called before processing LS (e.g. when sorting in setup)

  if (!(atom->mask[i] & groupbit)) return;

  if (storage_mode == WATERSHED) node_index[j] = node_index[i];

  atom_grid_style[j] = atom_grid_style[i];

  if (distributed_flag) {
    // atom2body is rebuilt after atoms are sorted or exchanged.
    if (atom_grid_style[i] != DISTRIBUTED) return;

    if (storage_mode == WATERSHED) {
      dist_ws_tables[j].clear();
      dist_ws_buffers[j].clear();

      for (auto entry : dist_ws_tables[i])
        dist_ws_tables[j][entry.first] = entry.second;
      for (auto entry : dist_ws_buffers[i])
        dist_ws_buffers[j][entry.first] = entry.second;

      dist_ws_tables[i].clear();
      dist_ws_buffers[i].clear();
    }
  }
}

/* ----------------------------------------------------------------------
   initialize one atom's array values, called when atom is created
------------------------------------------------------------------------- */

template <class Base>
void FixRigidSmallLSDEMT<Base>::set_arrays(int i)
{
  Base::set_arrays(i);
  bodyownLS[i] = -1;

  atom->ivector[index_ls_dem_touch_id][i] = -1;
  atom_grid_style[i] = -1;
  if (storage_mode == WATERSHED)
    node_index[i] = -1;
}

/* ----------------------------------------------------------------------
   pack global state of the fix into restart file:
   the atom velocities in the restart file are those of their bodies
------------------------------------------------------------------------- */

template <class Base>
void FixRigidSmallLSDEMT<Base>::write_restart(FILE *fp)
{
  if (comm->me == 0) {
    double list[1] = {1.0};
    int size = sizeof(list);
    fwrite(&size, sizeof(int), 1, fp);
    fwrite(list, sizeof(double), 1, fp);
  }
}

/* ----------------------------------------------------------------------
   use global state of the fix from restart file
------------------------------------------------------------------------- */

template <class Base>
void FixRigidSmallLSDEMT<Base>::restart(char *buf)
{
  auto *list = (double *) buf;
  restart_vel_flag = static_cast<int>(list[0]);
}

/* ----------------------------------------------------------------------
   write out restart info for mass, COM, inertia tensor to file
   identical format to inpfile option, so info can be read in when restarting
   each proc contributes info for rigid bodies it owns
------------------------------------------------------------------------- */

template <class Base>
void FixRigidSmallLSDEMT<Base>::write_restart_file(const char *file)
{
  FILE *fp;

  // do not write file if bodies have not yet been initialized

  if (!setupflag) return;

  // proc 0 opens file and writes header

  if (comm->me == 0) {
    auto outfile = std::string(file) + ".rigid";
    fp = fopen(outfile.c_str(),"w");
    if (fp == nullptr)
      error->one(FLERR, "Cannot open fix {} restart file {}: {}",
                 style, outfile, utils::getsyserror());

    utils::print(fp,"# fix rigid mass, COM, inertia tensor info for "
               "{} bodies on timestep {}\n\n",nbody,update->ntimestep);
    utils::print(fp,"{}\n",nbody);
  }

  // communication buffer for all my rigid body info
  // max_size = largest buffer needed by any proc
  // ncol = # of values per line in output file

  int ncol = ATTRIBUTE_PERBODY + n_extra_attributes + 4;
  int sendrow = nlocal_body;
  int maxrow;
  MPI_Allreduce(&sendrow,&maxrow,1,MPI_INT,MPI_MAX,world);

  double **buf;
  if (comm->me == 0) memory->create(buf,MAX(1,maxrow),ncol,"rigid/small:buf");
  else memory->create(buf,MAX(1,sendrow),ncol,"rigid/small/ls/dem:buf");

  // pack my rigid body info into buf
  // compute I tensor against xyz axes from diagonalized I and current quat
  // Ispace = P Idiag P_transpose
  // P is stored column-wise in exyz_space

  double p[3][3],pdiag[3][3],ispace[3][3];

  for (int i = 0; i < nlocal_body; i++) {
    MathExtra::col2mat(body[i].ex_space,body[i].ey_space,body[i].ez_space,p);
    MathExtra::times3_diag(p,body[i].inertia,pdiag);
    MathExtra::times3_transpose(pdiag,p,ispace);

    buf[i][0] = atom->molecule[body[i].ilocal];
    buf[i][1] = body[i].mass;
    buf[i][2] = body[i].xcm[0];
    buf[i][3] = body[i].xcm[1];
    buf[i][4] = body[i].xcm[2];
    buf[i][5] = ispace[0][0];
    buf[i][6] = ispace[1][1];
    buf[i][7] = ispace[2][2];
    buf[i][8] = ispace[0][1];
    buf[i][9] = ispace[0][2];
    buf[i][10] = ispace[1][2];
    buf[i][11] = body[i].vcm[0];
    buf[i][12] = body[i].vcm[1];
    buf[i][13] = body[i].vcm[2];
    buf[i][14] = body[i].angmom[0];
    buf[i][15] = body[i].angmom[1];
    buf[i][16] = body[i].angmom[2];
    buf[i][17] = (body[i].image & IMGMASK) - IMGMAX;
    buf[i][18] = (body[i].image >> IMGBITS & IMGMASK) - IMGMAX;
    buf[i][19] = (body[i].image >> IMG2BITS) - IMGMAX;

    // LSDEM quantities

    double qgrid[4];
    MathExtra::quatquat(body[i].quat, bodyLS[i].quatd2g, qgrid);

    buf[i][20] = (double) bodyLS[i].style;
    buf[i][21] = bodyLS[i].grid_scale;
    buf[i][22] = (double) bodyLS[i].file_id;
    buf[i][23] = qgrid[0];
    buf[i][24] = qgrid[1];
    buf[i][25] = qgrid[2];
    buf[i][26] = qgrid[3];
  }

  // write one chunk of rigid body info per proc to file
  // proc 0 pings each proc, receives its chunk, writes to file
  // all other procs wait for ping, send their chunk to proc 0

  int tmp,recvrow;

  if (comm->me == 0) {
    MPI_Status status;
    MPI_Request request;
    for (int iproc = 0; iproc < comm->nprocs; iproc++) {
      if (iproc) {
        MPI_Irecv(&buf[0][0],maxrow*ncol,MPI_DOUBLE,iproc,0,world,&request);
        MPI_Send(&tmp,0,MPI_INT,iproc,0,world);
        MPI_Wait(&request,&status);
        MPI_Get_count(&status,MPI_DOUBLE,&recvrow);
        recvrow /= ncol;
      } else recvrow = sendrow;

      for (int i = 0; i < recvrow; i++)
        fprintf(fp,TAGINT_FORMAT " %-1.16e %-1.16e %-1.16e %-1.16e "
                "%-1.16e %-1.16e %-1.16e %-1.16e %-1.16e %-1.16e "
                "%-1.16e %-1.16e %-1.16e %-1.16e %-1.16e %-1.16e %d %d %d "
                "%d %-1.16e %s %-1.16e %-1.16e %-1.16e %-1.16e\n",
                static_cast<tagint> (buf[i][0]),buf[i][1],
                buf[i][2],buf[i][3],buf[i][4],
                buf[i][5],buf[i][6],buf[i][7],
                buf[i][8],buf[i][9],buf[i][10],
                buf[i][11],buf[i][12],buf[i][13],
                buf[i][14],buf[i][15],buf[i][16],
                static_cast<int> (buf[i][17]),
                static_cast<int> (buf[i][18]),
                static_cast<int> (buf[i][19]),
                static_cast<int> (buf[i][20]), // Start of LS
                buf[i][21],
                id_to_gridfile[static_cast<int> (buf[i][22])].c_str(),
                buf[i][23],buf[i][24],buf[i][25],buf[i][26]);
    }

  } else {
    MPI_Recv(&tmp,0,MPI_INT,0,0,world,MPI_STATUS_IGNORE);
    MPI_Rsend(&buf[0][0],sendrow*ncol,MPI_DOUBLE,0,0,world);
  }

  // clean up and close file

  memory->destroy(buf);
  if (comm->me == 0) fclose(fp);
}

/* ----------------------------------------------------------------------
   initialize a molecule inserted by another fix, e.g. deposit or pour
   called when molecule is created
   nlocalprev = # of atoms on this proc before molecule inserted
   tagprev = atom ID previous to new atoms in the molecule
   xgeom = geometric center of new molecule
   vcm = COM velocity of new molecule
   quat = rotation of new molecule (around geometric center)
          relative to template in Molecule class
------------------------------------------------------------------------- */

template <class Base>
void FixRigidSmallLSDEMT<Base>::set_molecule(int nlocalprev, tagint tagprev, int imol,
                                 double *xgeom, double *vcm, double *quat)
{
  //TODO: modify to update LSDEM properties
  //   note that all global grids should be stored since molecules defined in advance
  //   need mechanism to store grids before distribution... or just require global grids for pouring
  //   need to update maxmol for pair ls/dem

  error->one(FLERR, "Molecule insertion not yet supported for fix rigid/small/ls/dem");

  int m;
  double ctr2com[3],ctr2com_rotate[3];
  double rotmat[3][3];

  // increment total # of rigid bodies

  nbody++;

  // loop over atoms I added for the new body

  int nlocal = atom->nlocal;
  if (nlocalprev == nlocal) return;

  tagint *tag = atom->tag;

  for (int i = nlocalprev; i < nlocal; i++) {
    bodytag[i] = tagprev + onemols[imol]->comatom;
    if (tag[i]-tagprev == onemols[imol]->comatom) bodyown[i] = nlocal_bodyLS;

    m = tag[i] - tagprev-1;
    displace[i][0] = onemols[imol]->dxbody[m][0];
    displace[i][1] = onemols[imol]->dxbody[m][1];
    displace[i][2] = onemols[imol]->dxbody[m][2];

    if (extended) {
      eflags[i] = 0;
      if (onemols[imol]->radiusflag) {
        eflags[i] |= SPHERE;
        eflags[i] |= OMEGA;
        eflags[i] |= TORQUE;
      }
    }

    if (bodyown[i] >= 0) {
      if (nlocal_bodyLS == nmax_body) grow_body();
      Body *b = &body[nlocal_bodyLS];
      b->mass = onemols[imol]->masstotal;
      b->natoms = onemols[imol]->natoms;
      b->xgc[0] = xgeom[0];
      b->xgc[1] = xgeom[1];
      b->xgc[2] = xgeom[2];

      // new COM = Q (onemols[imol]->xcm - onemols[imol]->center) + xgeom
      // Q = rotation matrix associated with quat

      MathExtra::quat_to_mat(quat,rotmat);
      MathExtra::sub3(onemols[imol]->com,onemols[imol]->center,ctr2com);
      MathExtra::matvec(rotmat,ctr2com,ctr2com_rotate);
      MathExtra::add3(ctr2com_rotate,xgeom,b->xcm);

      b->vcm[0] = vcm[0];
      b->vcm[1] = vcm[1];
      b->vcm[2] = vcm[2];
      b->inertia[0] = onemols[imol]->inertia[0];
      b->inertia[1] = onemols[imol]->inertia[1];
      b->inertia[2] = onemols[imol]->inertia[2];

      // final quat is product of insertion quat and original quat
      // true even if insertion rotation was not around COM

      MathExtra::quatquat(quat,onemols[imol]->quat,b->quat);
      MathExtra::q_to_exyz(b->quat,b->ex_space,b->ey_space,b->ez_space);

      MathExtra::transpose_matvec(b->ex_space,b->ey_space,b->ez_space,
                                  ctr2com_rotate,b->xgc_body);
      b->xgc_body[0] *= -1;
      b->xgc_body[1] *= -1;
      b->xgc_body[2] *= -1;

      b->angmom[0] = b->angmom[1] = b->angmom[2] = 0.0;
      b->omega[0] = b->omega[1] = b->omega[2] = 0.0;
      b->conjqm[0] = b->conjqm[1] = b->conjqm[2] = b->conjqm[3] = 0.0;

      b->image = ((imageint) IMGMAX << IMG2BITS) |
        ((imageint) IMGMAX << IMGBITS) | IMGMAX;
      b->ilocal = i;
      nlocal_bodyLS++;
    }
  }
}

/* ----------------------------------------------------------------------
   pack values for border communication at re-neighboring
------------------------------------------------------------------------- */

template <class Base>
int FixRigidSmallLSDEMT<Base>::pack_border(int n, int *list, double *buf)
{
  // body IDs for ghost/multi first, then the watershed node data

  int m = 0;
  if (comm_multi_flag) m += Base::pack_border(n, list, buf);
  if ((storage_mode != WATERSHED) || !ls_read_flag) return m;

  return m + pack_watershed(n, list, &buf[m]);
}

/* ----------------------------------------------------------------------
   pack the node index and, for distributed storage, the watershed bins of atoms
------------------------------------------------------------------------- */

template <class Base>
int FixRigidSmallLSDEMT<Base>::pack_watershed(int n, int *list, double *buf)
{
  int i, j;
  int m = 0;

  for (i = 0; i < n; i++) {
    j = list[i];

    buf[m++] = ubuf(node_index[j]).d;
    buf[m++] = ubuf(atom_grid_style[j]).d;

    if (atom_grid_style[j] == DISTRIBUTED) {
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
    }
  }
  return m;
}

/* ----------------------------------------------------------------------
   pack the node index and, for distributed storage, chunk ws_chunk of the
   watershed bins of atoms, owned bins first, then buffer bins
------------------------------------------------------------------------- */

template <class Base>
int FixRigidSmallLSDEMT<Base>::pack_watershed_chunk(int n, int *list, double *buf)
{
  int m = 0;
  const std::size_t lo = (std::size_t) ws_chunk * ws_chunk_size;

  for (int i = 0; i < n; i++) {
    const int j = list[i];
    buf[m++] = ubuf(node_index[j]).d;
    buf[m++] = ubuf(atom_grid_style[j]).d;
    if (atom_grid_style[j] != DISTRIBUTED) continue;

    const auto &flat = ws_flat[j];
    buf[m++] = (double) ws_ntable[j];
    buf[m++] = (double) flat.size();  // a relaying ghost may have only the first chunk
    const std::size_t hi = MIN(lo + ws_chunk_size, flat.size());
    for (std::size_t k = lo; k < hi; k++) {
      buf[m++] = ubuf(flat[k].first).d;
      buf[m++] = flat[k].second;
    }
  }
  return m;
}

/* ----------------------------------------------------------------------
   unpack the node index and chunk ws_chunk of the watershed bins of ghost atoms
------------------------------------------------------------------------- */

template <class Base>
void FixRigidSmallLSDEMT<Base>::unpack_watershed_chunk(int n, int first, double *buf)
{
  int m = 0;
  const std::size_t lo = (std::size_t) ws_chunk * ws_chunk_size;

  for (int i = first; i < first + n; i++) {
    node_index[i] = (int) ubuf(buf[m++]).i;
    atom_grid_style[i] = (int) ubuf(buf[m++]).i;
    if (atom_grid_style[i] != DISTRIBUTED) continue;

    const std::size_t n_table = (std::size_t) buf[m++];
    const std::size_t available = (std::size_t) buf[m++];
    if (ws_chunk == 0) {
      dist_ws_tables[i].clear();
      dist_ws_buffers[i].clear();
      ws_flat[i].clear();
      ws_ntable[i] = n_table;
    }
    const std::size_t hi = MIN(lo + ws_chunk_size, available);
    for (std::size_t k = lo; k < hi; k++) {
      const int bin = (int) ubuf(buf[m++]).i;
      const double value = buf[m++];
      ws_flat[i].emplace_back(bin, value);
      if (k < n_table)
        dist_ws_tables[i].insert(std::make_pair(bin, value));
      else
        dist_ws_buffers[i].insert(std::make_pair(bin, value));
    }
  }
}

/* ----------------------------------------------------------------------
   unpack values for border communication at re-neighboring
------------------------------------------------------------------------- */

template <class Base>
int FixRigidSmallLSDEMT<Base>::unpack_border(int n, int first, double *buf)
{
  int m = 0;
  if (comm_multi_flag) m += Base::unpack_border(n, first, buf);
  if ((storage_mode != WATERSHED) || !ls_read_flag) return m;

  return m + unpack_watershed(n, first, &buf[m]);
}

/* ----------------------------------------------------------------------
   unpack the node index and, for distributed storage, the watershed bins of ghost atoms
------------------------------------------------------------------------- */

template <class Base>
int FixRigidSmallLSDEMT<Base>::unpack_watershed(int n, int first, double *buf)
{
  int i, last;

  int m = 0;
  last = first + n;
  for (i = first; i < last; i++) {

    node_index[i] = (int) ubuf(buf[m++]).i;
    atom_grid_style[i] = (int) ubuf(buf[m++]).i;
    if (atom_grid_style[i] == DISTRIBUTED) {
      if (local_watersheds(atom, comm)) continue;
      m += LSDEMExtra::unpack_watershed_bins(&buf[m], dist_ws_tables[i]);
      m += LSDEMExtra::unpack_watershed_bins(&buf[m], dist_ws_buffers[i]);
    }
  }

  return m;
}

/* ----------------------------------------------------------------------
   pack values in local atom-based arrays for exchange with another proc
------------------------------------------------------------------------- */

template <class Base>
int FixRigidSmallLSDEMT<Base>::pack_exchange(int i, double *buf)
{
  int m = Base::pack_exchange(i, buf);

  // atom not in a rigid body

  if (!bodytag[i]) return m;

  if (storage_mode == WATERSHED)
    buf[m++] = ubuf(node_index[i]).d;
  buf[m++] = ubuf(atom_grid_style[i]).d;

  // handle distributed watershed here to adjust size

  if (atom_grid_style[i] == DISTRIBUTED && storage_mode == WATERSHED) {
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
  }

  // atom does not own its rigid body

  if (bodyownLS[i] < 0) {
    buf[m++] = 0;
    return m;
  }

  // body info for atom that owns a rigid body

  buf[m++] = 1;
  memcpy(&buf[m], &bodyLS[bodyownLS[i]], sizeof(BodyLS));
  m += bodysizeLS;

  return m;
}

/* ----------------------------------------------------------------------
   unpack values in local atom-based arrays from exchange with another proc
------------------------------------------------------------------------- */

template <class Base>
int FixRigidSmallLSDEMT<Base>::unpack_exchange(int nlocal, double *buf)
{
  int m = Base::unpack_exchange(nlocal, buf);

  // atom not in a rigid body

  if (!bodytag[nlocal]) {
    bodyownLS[nlocal] = -1;
    return m;
  }

  if (storage_mode == WATERSHED)
    node_index[nlocal] = (int) ubuf(buf[m++]).i;
  atom_grid_style[nlocal] = (int) ubuf(buf[m++]).i;

  // note: must NOT early-return here, otherwise the own-body flag and
  // BodyLS struct below would never be unpacked for atoms in GLOBAL bodies

  if (atom_grid_style[nlocal] == DISTRIBUTED && storage_mode == WATERSHED) {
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
  }

  // atom does not own its rigid body

  bodyownLS[nlocal] = static_cast<int> (buf[m++]);
  if (bodyownLS[nlocal] == 0) {
    bodyownLS[nlocal] = -1;
    return m;
  }

  // body info for atom that owns a rigid body

  if (nlocal_bodyLS == nmax_bodyLS) grow_body_ls();
  memcpy(&bodyLS[nlocal_bodyLS], &buf[m], sizeof(BodyLS));
  m += bodysizeLS;
  bodyLS[nlocal_bodyLS].ilocal = nlocal;
  bodyownLS[nlocal] = nlocal_bodyLS++;

  return m;
}

/* ----------------------------------------------------------------------
   only pack body info if own or ghost atom owns the body
   for FULL_BODY, send 0/1 flag with every atom
------------------------------------------------------------------------- */

template <class Base>
int FixRigidSmallLSDEMT<Base>::pack_forward_comm(int n, int *list, double *buf,
                                     int /*pbc_flag*/, int * /*pbc*/)
{
  int m, i, j;
  if (commflag_ls == INITIAL_LS) {
    double *quatd2g;
    m = 0;
    for (i = 0; i < n; i++) {
      j = list[i];
      if (bodyownLS[j] < 0) continue;
      quatd2g = bodyLS[bodyownLS[j]].quatd2g;
      buf[m++] = quatd2g[0];
      buf[m++] = quatd2g[1];
      buf[m++] = quatd2g[2];
      buf[m++] = quatd2g[3];
    }
  } else if (commflag_ls == PROCESS_GS) {
    m = 0;
    for (i = 0; i < n; i++) {
      j = list[i];
      buf[m++] = ubuf(atom_grid_style[j]).d;
    }
  } else if (commflag_ls == SUBGRID_LS) {
    double **grid_values = atom->darray[index_grid_values];
    double **grid_min_local = atom->darray[index_grid_min];
    int ngrid = subgrid_size[0] * subgrid_size[1] * subgrid_size[2];
    m = 0;
    for (i = 0; i < n; i++) {
      j = list[i];
      for (int k = 0; k < ngrid; k++)
        buf[m++] = grid_values[j][k];
      buf[m++] = grid_min_local[j][0];
      buf[m++] = grid_min_local[j][1];
      buf[m++] = grid_min_local[j][2];
    }
  } else if (commflag_ls == PREFORCE_LS) {
    double **grain_com = atom->xcom;
    double **grain_quat = atom->quat;
    double **grain_omega = atom->omega;
    m = 0;
    for (i = 0; i < n; i++) {
      j = list[i];
      buf[m++] = ubuf(bodytag[j]).d;
      buf[m++] = grain_com[j][0];
      buf[m++] = grain_com[j][1];
      buf[m++] = grain_com[j][2];
      buf[m++] = grain_omega[j][0];
      buf[m++] = grain_omega[j][1];
      buf[m++] = grain_omega[j][2];
      buf[m++] = grain_quat[j][0];
      buf[m++] = grain_quat[j][1];
      buf[m++] = grain_quat[j][2];
      buf[m++] = grain_quat[j][3];
    }
  } else if (commflag_ls == FULL_BODY_LS) {
    m = 0;
    for (i = 0; i < n; i++) {
      j = list[i];
      if (bodyownLS[j] < 0) buf[m++] = 0;
      else  {
        buf[m++] = 1;
        memcpy(&buf[m], &bodyLS[bodyownLS[j]], sizeof(BodyLS));
        m += bodysizeLS;
      }
    }
  } else if (commflag_ls == WATERSHED_LS) {
    m = pack_watershed_chunk(n, list, buf);
  } else {
    m = Base::pack_forward_comm(n, list, buf, 0, nullptr);
  }
  return m;
}

/* ----------------------------------------------------------------------
   only ghost atoms are looped over
   for FULL_BODY, store a new ghost body if this atom owns it
   for other commflag values, only unpack body info if atom owns it
------------------------------------------------------------------------- */

template <class Base>
void FixRigidSmallLSDEMT<Base>::unpack_forward_comm(int n, int first, double *buf)
{
  int m, i, j, last;
  last = first + n;
  m = 0;

  if (commflag_ls == INITIAL_LS) {
    double *quatd2g;
    for (i = first; i < last; i++) {
      if (bodyownLS[i] < 0) continue;
      quatd2g = bodyLS[bodyownLS[i]].quatd2g;
      quatd2g[0] = buf[m++];
      quatd2g[1] = buf[m++];
      quatd2g[2] = buf[m++];
      quatd2g[3] = buf[m++];
    }
  } else if (commflag_ls == PROCESS_GS) {
    for (i = first; i < last; i++) {
      atom_grid_style[i] = ubuf(buf[m++]).i;
    }
  } else if (commflag_ls == SUBGRID_LS) {
    double **grid_values = atom->darray[index_grid_values];
    double **grid_min_local = atom->darray[index_grid_min];
    int ngrid = subgrid_size[0] * subgrid_size[1] * subgrid_size[2];
    for (i = first; i < last; i++) {
      for (int k = 0; k < ngrid; k++)
        grid_values[i][k] = buf[m++];
      grid_min_local[i][0] = buf[m++];
      grid_min_local[i][1] = buf[m++];
      grid_min_local[i][2] = buf[m++];
    }
  } else if (commflag_ls == PREFORCE_LS) {
    double **grain_com = atom->xcom;
    double **grain_quat = atom->quat;
    double **grain_omega = atom->omega;
    for (i = first; i < last; i++) {
      bodytag[i] = (tagint) ubuf(buf[m++]).i;
      grain_com[i][0] = buf[m++];
      grain_com[i][1] = buf[m++];
      grain_com[i][2] = buf[m++];
      grain_omega[i][0] = buf[m++];
      grain_omega[i][1] = buf[m++];
      grain_omega[i][2] = buf[m++];
      grain_quat[i][0] = buf[m++];
      grain_quat[i][1] = buf[m++];
      grain_quat[i][2] = buf[m++];
      grain_quat[i][3] = buf[m++];
    }
  } else if (commflag_ls == FULL_BODY_LS) {
    for (i = first; i < last; i++) {
      bodyownLS[i] = static_cast<int> (buf[m++]);

      if (bodyownLS[i] == 0) bodyownLS[i] = -1;
      else {
        j = nlocal_bodyLS + nghost_bodyLS;
        if (j == nmax_bodyLS) grow_body_ls();
        memcpy(&bodyLS[j], &buf[m], sizeof(BodyLS));
        m += bodysizeLS;
        bodyLS[j].ilocal = i;
        bodyownLS[i] = j;
        nghost_bodyLS++;
      }
    }
  } else if (commflag_ls == WATERSHED_LS) {
    unpack_watershed_chunk(n, first, buf);
  } else {
    Base::unpack_forward_comm(n, first, buf);
  }
}

/* ----------------------------------------------------------------------
   only ghost atoms are looped over
   only pack body info if atom owns it
------------------------------------------------------------------------- */

template <class Base>
int FixRigidSmallLSDEMT<Base>::pack_reverse_comm(int n, int first, double *buf)
{
  if (commflag_rev_ls == RPARENT) {
    int m = Base::pack_reverse_comm(n, first, buf);
    return m;
  }

  if (commflag_rev_ls == RTAGMIN) {
    int i, m, last;

    m = 0;
    last = first + n;

    for (i = first; i < last; i++) {
      if (bodyown[i] < 0) continue;
      buf[m++] = ubuf(bodyLS[bodyown[i]].tagmin).d;
    }
    return m;
  }
  return 0;
}

/* ----------------------------------------------------------------------
   only unpack body info if own or ghost atom owns the body
------------------------------------------------------------------------- */

template <class Base>
void FixRigidSmallLSDEMT<Base>::unpack_reverse_comm(int n, int *list, double *buf)
{
  if (commflag_rev_ls == RPARENT)
    Base::unpack_reverse_comm(n, list, buf);

  if (commflag_rev_ls == RTAGMIN) {
    int i, j, m;
    tagint tagcomm;
    m = 0;
    for (i = 0; i < n; i++) {
      j = list[i];
      if (bodyown[j] < 0) continue;
      tagcomm = (tagint) ubuf(buf[m++]).i;
      bodyLS[bodyown[j]].tagmin = MIN(bodyLS[bodyown[j]].tagmin, tagcomm);
    }
  }
}

/* ----------------------------------------------------------------------
   grow bodyLS data structure
------------------------------------------------------------------------- */

template <class Base>
void FixRigidSmallLSDEMT<Base>::grow_body_ls()
{
  nmax_bodyLS += DELTA_BODY;
  bodyLS = (BodyLS *) memory->srealloc(bodyLS, nmax_bodyLS * sizeof(BodyLS),
                                   "rigid/small/ls/dem:bodyLS");

  for (int i = nmax_bodyLS - DELTA_BODY; i < nmax_bodyLS; i++)
    bodyLS[i].style = -1;
}

/* ----------------------------------------------------------------------
   memory usage of local atom-based arrays
------------------------------------------------------------------------- */

template <class Base>
double FixRigidSmallLSDEMT<Base>::memory_usage()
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
  double bytes = Base::memory_usage();

  bytes += memory->usage(bodyownLS, nmax);
  bytes += (double) nmax_bodyLS * sizeof(BodyLS);
  bytes += memory->usage(atom_grid_style, nmax);

  bytes += memory->usage(itensor_custom, nlocal_body, 6);
  bytes += memory->usage(xcm_custom, nlocal_body, 3);
  bytes += memory->usage(mass_custom, nlocal_body);
  bytes += memory->usage(quat_custom, nlocal_body, 4);

  if (storage_mode == WATERSHED) {
    bytes += memory->usage(node_index, nmax);
    bytes += global_watershed_usage(global_ws_tables);
    bytes += global_watershed_usage(global_ws_buffers);
    bytes += distributed_watershed_usage(dist_ws_tables);
    bytes += distributed_watershed_usage(dist_ws_buffers);

    bytes += (double) ws_flat.capacity() *
      sizeof(std::vector<std::pair<int, double>>);
    for (const auto &flat : ws_flat)
      bytes += (double) flat.capacity() * sizeof(std::pair<int, double>);
    bytes += (double) ws_ntable.capacity() * sizeof(std::size_t);
  }

  if (global_grids) {
    // count every allocated global grid, including copies made by duplicate/data
    bytes += (double) n_global_grids * sizeof(double *);
    for (const int size : global_grid_size_flat) bytes += (double) size * sizeof(double);
  }

  return bytes;
}

/* ----------------------------------------------------------------------
   read the fix infile in one of two passes
     perbody = 0, from init(): collect unique gridfile names and scale factors,
       set distributed/global flags, no per-body values are stored
     perbody = 1, from setup_pre_neighbor(): store mass, xcm, and quat for
       bodies this proc owns, after any migration during setup
------------------------------------------------------------------------- */

template <class Base>
void FixRigidSmallLSDEMT<Base>::read_infile(int perbody)
{
  tagint id;
  int nchunk, eofflag, nlines;
  FILE *fp = nullptr;
  char *eof, *start, *next, *buf;
  char line[MAXLINE] = {'\0'};
  std::string gridfile;

  // create local hash with key/value pairs
  // key = mol ID of bodies my atoms own
  // value = index into local body array

  int nlocal = atom->nlocal;

  std::unordered_map<tagint,int> hash;
  if (perbody) {
    for (int i = 0; i < nlocal; i++)
      if (bodyown[i] >= 0) hash[atom->molecule[i]] = bodyown[i];

    // check for missing/duplicate body definitions
    for (int i = 0; i < nlocal_body; i++)
      mass_custom[i] = -1;
  }

  if (comm->me == 0) {
    fp = fopen(inpfile,"r");
    if (fp == nullptr)
      error->one(FLERR, "Cannot open fix rigid/small/ls/dem infile {}: {}", inpfile, utils::getsyserror());
    while (true) {
      eof = fgets(line, MAXLINE, fp);
      if (eof == nullptr) error->one(FLERR, "Unexpected end of fix rigid/small/ls/dem infile");
      start = &line[strspn(line, " \t\n\v\f\r")];
      if (*start != '\0' && *start != '#') break;
    }
    nlines = utils::inumeric(FLERR, utils::trim(line), true, lmp);
    if (nlines == 0) fclose(fp);
  }
  MPI_Bcast(&nlines, 1, MPI_INT, 0, world);

  if (nlines == 0) error->all(FLERR, "Fix rigid/small/ls/dem requires a nonempty infile");
  else if (nlines < 0) error->all(FLERR, "Fix rigid infile has incorrect format");

  auto buffer = new char[CHUNK * MAXLINE];
  int nread = 0;
  int me = comm->me;
  int mem_style, set_size, skip, m;
  double scale;
  LSData mydata;
  while (nread < nlines) {
    nchunk = MIN(nlines - nread, CHUNK);
    eofflag = utils::read_lines_from_file(fp, nchunk, MAXLINE, buffer, me, world);
    if (eofflag) error->all(FLERR, "Unexpected end of fix rigid/small/ls/dem infile");

    buf = buffer;
    next = strchr(buf, '\n');
    *next = '\0';
    int nwords = utils::count_words(utils::trim_comment(buf));
    *next = '\n';

    if (nwords == (ATTRIBUTE_PERBODY + n_extra_attributes)) {
      read_quat = 0;
    } else if (nwords == (ATTRIBUTE_PERBODY + n_extra_attributes + 4)) {
      read_quat = 1;
    } else {
      error->all(FLERR, "Incorrect rigid body format in fix rigid/small/ls/dem file");
    }

    for (int i = 0; i < nchunk; i++) {
      next = strchr(buf,'\n');
      *next = '\0';

      try {
        ValueTokenizer values(buf);
        id = values.next_tagint();

        if (id <= 0 || id > maxmol)
          error->all(FLERR,"Invalid rigid body molecule ID {} in fix {} file", id, style);

        skip = 0;
        if (hash.find(id) == hash.end()) {
          skip = 1;
        } else {
          m = hash[id];
          skip = 0;
        }

        if (!skip) {
          if (mass_custom[m] != -1)
              error->one(FLERR, "Duplicate rigid body molecule ID {} in fix {} file", id, style);
          mass_custom[m] = values.next_double();
          xcm_custom[m][0] = values.next_double();
          xcm_custom[m][1] = values.next_double();
          xcm_custom[m][2] = values.next_double();
        } else {
          values.skip(4);
        }

        values.skip(15);
        mem_style = values.next_int();

        if (mem_style != DISTRIBUTED && mem_style != GLOBAL)
          throw TokenizerException("invalid_rigid memory model ", std::to_string(mem_style));

        scale = values.next_double();
        if (scale <= 0)
          error->one(FLERR, "Invalid scaling factor {}", scale);

        gridfile = values.next_string();

        // gridfile metadata is only collected once, in the init() pass
        if (!perbody) {
          if (mem_style == GLOBAL)
            global_flag = 1;
          if (mem_style == DISTRIBUTED)
            distributed_flag = 1;

          if (gridfile_data.find(gridfile) == gridfile_data.end()) {
            set_size = gridfile_data.size();
            gridfile_data[gridfile] = mydata;
            gridfile_data[gridfile].style = mem_style;
            gridfile_data[gridfile].id = set_size;
            id_to_gridfile[set_size] = gridfile;
            gridfile_to_id[gridfile] = set_size;
          } else {
            if (gridfile_data[gridfile].style != mem_style)
              error->all(FLERR, "Grid file {} has two different memory styles", gridfile);
          }

          gridfile_data[gridfile].bodies.push_back(id);
          gridfile_data[gridfile].scales.push_back(scale);
        }

        if (read_quat) {
          if (!skip) {
            quat_custom[m][0] = values.next_double();
            quat_custom[m][1] = values.next_double();
            quat_custom[m][2] = values.next_double();
            quat_custom[m][3] = values.next_double();
          } else {
            values.skip(4);
          }
        }
      } catch (TokenizerException &e) {
        error->all(FLERR, "Invalid fix rigid/small/ls/dem infile: {}", e.what());
      }
      buf = next + 1;
    }
    nread += nchunk;
  }

  if (comm->me == 0) fclose(fp);

  if (perbody)
    for (int i = 0; i < nlocal_body; i++)
      if (mass_custom[i] == -1)
        error->one(FLERR, "Must define all bodies in infile for ls/dem");

  delete[] buffer;
}

/* ----------------------------------------------------------------------
   read per rigid body level-set grid values from user-provided file
   files gridfiles to read from stored previously by readfile() function
   first line = grid_sizex grid_sizey grid_sizez
   followed by grid_sizex * grid_sizey * grid_sizez lines of level set values at the grid points
   which = 0, read only metadata of the level-set grid
   which = 1, read the values of the level-set grid
   for context, see function in FixRigidLSDEM
------------------------------------------------------------------------- */

template <class Base>
void FixRigidSmallLSDEMT<Base>::read_gridfile(int which, std::string filename, double *grid_values)
{
  int dim = domain->dimension;
  int grid_shape_buf[3];
  double grid_size_buf[4];
  int nchunk, eofflag;
  FILE *fp = nullptr;
  char *eof, *start, *next, *buf;
  char line[MAXLINE] = {'\0'};

  int nlines = 1;
  const char* gridfile = filename.c_str();
  if (comm->me == 0) {
    fp = fopen(gridfile, "r");
    if (fp == nullptr) {
      error->one(FLERR, "Cannot open fix rigid/small/ls/dem gridfile {}: {}", gridfile, utils::getsyserror());
    } while (true) {
      eof = fgets(line, MAXLINE, fp);
      if (eof == nullptr) error->one(FLERR,"Unexpected end of fix rigid/small/ls/dem gridfile");
      start = &line[strspn(line, " \t\n\v\f\r")];
      if (*start != '\0' && *start != '#') break;
    }
    auto grid_shape = utils::split_words(line);
    if (grid_shape.size() != dim)
      error->one(FLERR, "Fix rigid/small/ls/dem gridfile {} has {} dimensions but simulation is {}D",
                          gridfile, grid_shape.size(), dim);
    for (int idim = 0; idim < dim; idim++)
      grid_shape_buf[idim] = utils::inumeric(FLERR, grid_shape[idim], false, lmp);

    eof = fgets(line, MAXLINE, fp);
    if (eof == nullptr) error->one(FLERR, "Unexpected end of fix rigid/small/ls/dem gridfile");
    grid_size_buf[0] = utils::numeric(FLERR, utils::trim(line), false, lmp);
    if (grid_size_buf[0] <= 0.0)
      error->one(FLERR, "Grid stride for rigid/small/ls/dem gridfile {} must be positive", gridfile);

    eof = fgets(line, MAXLINE, fp);
    if (eof == nullptr) error->one(FLERR, "Unexpected end of fix rigid/small/ls/dem gridfile");
    auto grid_corner = utils::split_words(line);
    if (grid_corner.size() != dim)
      error->one(FLERR, "Fix rigid/small/ls/dem gridfile {} specifies {} grid corner cooridnates but simulation is {}D",
                          gridfile, grid_corner.size(), dim);
    for (int idim = 0; idim < dim; idim++)
      grid_size_buf[idim + 1] = utils::numeric(FLERR, grid_corner[idim], false, lmp);
    if (which == 0)
      utils::logmesg(lmp, "Reading ls/dem grid data from file {}\n", gridfile);
  }
  MPI_Bcast(grid_shape_buf, dim, MPI_INT, 0, world);
  MPI_Bcast(grid_size_buf, dim + 1, MPI_DOUBLE, 0, world);

  for (int idim = 0; idim < dim; idim++)
    nlines *= grid_shape_buf[idim];

  if (nlines == 0) return;
  else if (nlines < 0) error->all(FLERR, "Fix rigid/small/ls/dem gridfile has incorrect format");

  if (which == 0) {
    gridfile_data[gridfile].stride = grid_size_buf[0];
    for (int idim = 0; idim < dim; idim++) {
      gridfile_data[gridfile].grid_min[idim] = grid_size_buf[idim + 1];
      gridfile_data[gridfile].grid_size[idim] = (int) grid_shape_buf[idim];
    }

    if (dim == 2) {
      gridfile_data[gridfile].grid_min[2] = 0.0;
      gridfile_data[gridfile].grid_size[2] = 1;
    }

  } else {
    auto buffer = new char[CHUNK * MAXLINE];
    int nread = 0;
    int me = comm->me;
    while (nread < nlines) {
      nchunk = MIN(nlines-nread, CHUNK);
      eofflag = utils::read_lines_from_file(fp, nchunk, MAXLINE, buffer, me, world);
      if (eofflag) error->all(FLERR, "Unexpected end of fix rigid/small/ls/dem gridfile");

      buf = buffer;
      next = strchr(buf, '\n');
      *next = '\0';
      int nwords = utils::count_words(utils::trim_comment(buf));
      *next = '\n';

      if (nwords != 1)
        error->all(FLERR, "LSDEM gridfile format requires one entry per line");

      for (int i = 0; i < nchunk; i++) {
        next = strchr(buf, '\n');
        *next = '\0';

        try {
          ValueTokenizer values(buf);
          grid_values[nread + i] = values.next_double();
        } catch (TokenizerException &e) {
          error->all(FLERR, "Invalid fix rigid/small/ls/dem gridfile: {}", e.what());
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
   Set the size, scaled minimum corner, and scaled stride of the grid of a grain,
   these only depend on the header of the grid file and the scale of the grain
------------------------------------------------------------------------- */

template <class Base>
void FixRigidSmallLSDEMT<Base>::set_grid_geometry(int ibody, int *grid_size, double *grid_min)
{
  double scale = bodyLS[ibody].grid_scale;

  bodyLS[ibody].grid_size[0] = grid_size[0];
  bodyLS[ibody].grid_size[1] = grid_size[1];
  bodyLS[ibody].grid_size[2] = grid_size[2];

  bodyLS[ibody].grid_min[0] = grid_min[0] * scale;
  bodyLS[ibody].grid_min[1] = grid_min[1] * scale;
  bodyLS[ibody].grid_min[2] = grid_min[2] * scale;

  bodyLS[ibody].grid_stride *= scale;
}

/* ----------------------------------------------------------------------
   Using a full level set, calculate properites of grain,
   stride and grid_min are the unscaled values from the grid file
------------------------------------------------------------------------- */

template <class Base>
void FixRigidSmallLSDEMT<Base>::compute_grain_properties(int ibody, int *grid_size, double *grid_min, double stride, double *grid_values)
{
  int dimension = domain->dimension;
  double com_temp[3];

  bodyLS[ibody].grid_vol = compute_grid_properties(grid_size, stride, grid_values, com_temp, itensor_custom[ibody], dimension);

  if (bodyLS[ibody].grid_vol < 0)
    error->all(FLERR, "Non-inertial reference frame for level set in {}", id_to_gridfile[bodyLS[ibody].file_id]);

  // Check CoM misalignment, would apply forces/rotations at incorrect positions
  double sum[3];
  MathExtra::add3(grid_min, com_temp, sum);
  if (MathExtra::len3(sum) > (0.5 * stride))
    error->all(FLERR, "Centre of mass computed from LS grid does not agree with provided value, grid min at {} {} {} and CoM computed at {} {} {}",
    grid_min[0], grid_min[1], grid_min[2], com_temp[0], com_temp[1], com_temp[2]);

  // Surface area calculation
  //   default epsilon (diff between inner and outer) = 2x grid stride.

  double area = compute_surface_area(dimension, grid_size, stride, grid_values);
  if (!((area > 0.0) && std::isfinite(area)))
    error->all(FLERR, "Invalid surface area calculated {}", area);
  bodyLS[ibody].node_area = area;

  // Scale relevant quantities by grain size, the grid geometry was scaled in set_grid_geometry()

  double scale = bodyLS[ibody].grid_scale;
  double scale2 = scale * scale;
  double scale3 = scale * scale2;
  double density = mass_custom[ibody] / bodyLS[ibody].grid_vol;
  if (dimension == 3) {
    bodyLS[ibody].node_area *= scale2;
    bodyLS[ibody].grid_vol *= scale3;
    for (int a = 0; a < 6; a++)
      itensor_custom[ibody][a] *= density * scale2 * scale3;
  } else {
    bodyLS[ibody].node_area *= scale;
    bodyLS[ibody].grid_vol *= scale2;
    for (int a = 0; a < 6; a++)
      itensor_custom[ibody][a] *= density * scale2 * scale2;
  }
}

/* ----------------------------------------------------------------------
   Find the value of node (atom) i in j's LS grid
   see FixRigidLSDEM for context and explanation
------------------------------------------------------------------------- */

template <class Base>
double FixRigidSmallLSDEMT<Base>::get_ls_value(int i, int j, int currentbin, double *normal, double *x_local)
{
  if (storage_mode == WATERSHED)
    return get_ls_value_watershed(i, j, currentbin, normal, x_local);
  else
    return get_ls_value_array(i, j, normal);
}

/* ---------------------------------------------------------------------- */

template <class Base>
int FixRigidSmallLSDEMT<Base>::get_bin(int i, int j, double *x_local)
{
  double **x = atom->x;
  double **grain_com = atom->xcom;
  double **grain_quat = atom->quat;
  int jbody = atom2body[j];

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

  int ngrid[3];
  if (storage_mode == ARRAY && bodyLS[jbody].style == DISTRIBUTED) {
    // Translate local coordinates relative to lower corner of the node's grid
    double **local_grid_min = atom->darray[index_grid_min];
    MathExtra::sub3(x_local, local_grid_min[j], x_local);
    ngrid[0] = subgrid_size[0];
    ngrid[1] = subgrid_size[1];
    ngrid[2] = subgrid_size[2];
  } else {
    MathExtra::sub3(x_local, bodyLS[jbody].grid_min, x_local);
    // Translate local coordinates relative to lower corner of the grain's grid
    ngrid[0] = bodyLS[jbody].grid_size[0];
    ngrid[1] = bodyLS[jbody].grid_size[1];
    ngrid[2] = bodyLS[jbody].grid_size[2];
  }

  // Normalise the coordinates to be in units of the number of grid cells.
  MathExtra::scale3(1.0 / bodyLS[jbody].grid_stride, x_local);

  int currentbin = int(x_local[0]) + int(x_local[1]) * ngrid[0] + int(x_local[2]) * ngrid[0] * ngrid[1];

  return currentbin;
}

/* ---------------------------------------------------------------------- */

template <class Base>
int FixRigidSmallLSDEMT<Base>::check_watershed_bin(int currentbin, int j)
{
  int jbody = atom2body[j];
  if (bodyLS[jbody].style == DISTRIBUTED ) {
    const int slot = watershed_slot(atom, comm, error, j);
    if (dist_ws_tables[slot].find(currentbin) != dist_ws_tables[slot].end())
      return 1;
  } else {
    int gj = bodyLS[jbody].grid_index;
    int ni_j = node_index[j];
    if (global_ws_tables[gj][ni_j].find(currentbin) != global_ws_tables[gj][ni_j].end())
      return 1;
  }

  return 0;
}

/* ---------------------------------------------------------------------- */

template <class Base>
double FixRigidSmallLSDEMT<Base>::get_ls_value_watershed(int i, int j, int currentbin, double *normal, double *x_local)
{
  int ngrid[3], ix[3];
  int jbody = atom2body[j];

  int id = bodyLS[jbody].file_id;

  ngrid[0] = bodyLS[jbody].grid_size[0];
  ngrid[1] = bodyLS[jbody].grid_size[1];
  ngrid[2] = bodyLS[jbody].grid_size[2];
  ix[0] = int(x_local[0]);
  ix[1] = int(x_local[1]);
  ix[2] = int(x_local[2]);

  int dim = domain->dimension;
  std::unordered_map<int, double> *mytable;
  std::unordered_map<int, double> *mybuffer;

  if (bodyLS[jbody].style == DISTRIBUTED) {
    const int slot = watershed_slot(atom, comm, error, j);
    mytable = &dist_ws_tables[slot];
    mybuffer = &dist_ws_buffers[slot];
  } else {
    int gj = bodyLS[jbody].grid_index;
    int ni_j = node_index[j];
    mytable = &global_ws_tables[gj][ni_j];
    mybuffer = &global_ws_buffers[gj][ni_j];
  }

  // The watershed tables of both styles hold the values of the grid file, so they are compared
  //   with the stride of the grid file and scaled afterwards
  const double scale = bodyLS[jbody].grid_scale;
  double dist = interpolate_LS_watershed(dim, currentbin, mytable, mybuffer, ngrid, x_local, ix,
                                         normal, bodyLS[jbody].grid_stride / scale);
  dist *= scale;

  // Rotate normal back to global coordinates, it is only used for a contact (dist < 0)
  double **grain_quat = atom->quat;
  if (dist < 0.0) MathExtra::quatrotvec(grain_quat[j], normal, normal);

  return dist;
}

/* ---------------------------------------------------------------------- */

template <class Base>
double FixRigidSmallLSDEMT<Base>::get_ls_value_array(int i, int j, double *normal)
{
  int ngrid[3], ix[3];
  double x_local[3];
  int jbody = atom2body[j];
  int currentbin = get_bin(i, j, x_local);

if (bodyLS[jbody].style == DISTRIBUTED) {
    ngrid[0] = subgrid_size[0];
    ngrid[1] = subgrid_size[1];
    ngrid[2] = subgrid_size[2];
  } else {
    ngrid[0] = bodyLS[jbody].grid_size[0];
    ngrid[1] = bodyLS[jbody].grid_size[1];
    ngrid[2] = bodyLS[jbody].grid_size[2];
  }

  ix[0] = int(x_local[0]);
  ix[1] = int(x_local[1]);
  ix[2] = int(x_local[2]);

  int ncol, nrow, nslice;
  double *mygrid;
  if (bodyLS[jbody].style == DISTRIBUTED) {
    mygrid = atom->darray[index_grid_values][j];
  } else {
    mygrid = global_grids[bodyLS[jbody].grid_index];
  }

  int dim = domain->dimension;
  // Global grids hold the values of the grid file, distributed ones the scaled values,
  //   the stride must be in the same units as the values
  const double scale = (bodyLS[jbody].style == GLOBAL) ? bodyLS[jbody].grid_scale : 1.0;
  double jstride = bodyLS[jbody].grid_stride / scale;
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

template <class Base>
void FixRigidSmallLSDEMT<Base>::get_grid_info(int j, GridInfo &g)
{
  int jbody = atom2body[j];

  g.global = (bodyLS[jbody].style == GLOBAL) ? 1 : 0;
  g.stride = bodyLS[jbody].grid_stride;
  g.scale = bodyLS[jbody].grid_scale;
  g.ws_table = g.ws_buffer = nullptr;
  if (storage_mode == WATERSHED) {
    for (int k = 0; k < 3; k++) {
      g.ngrid[k] = bodyLS[jbody].grid_size[k];
      g.grid_min[k] = bodyLS[jbody].grid_min[k];
    }
    if (bodyLS[jbody].style == DISTRIBUTED) {
      g.ws_node = node_index[j];
      g.ws_file = id_to_gridfile.at(bodyLS[jbody].file_id).c_str();
      const int slot = watershed_slot(atom, comm, error, j);
      g.ws_table = &dist_ws_tables[slot];
      g.ws_buffer = &dist_ws_buffers[slot];
    } else {
      g.ws_table = &global_ws_tables[bodyLS[jbody].grid_index][node_index[j]];
      g.ws_buffer = &global_ws_buffers[bodyLS[jbody].grid_index][node_index[j]];
    }
    g.values = nullptr;
    g.nvalues = 0;
    return;
  }
  if (bodyLS[jbody].style == DISTRIBUTED) {
    double **local_grid_min = atom->darray[index_grid_min];
    for (int k = 0; k < 3; k++) {
      g.ngrid[k] = subgrid_size[k];
      g.grid_min[k] = local_grid_min[j][k];
    }
    g.values = atom->darray[index_grid_values][j];
  } else {
    for (int k = 0; k < 3; k++) {
      g.ngrid[k] = bodyLS[jbody].grid_size[k];
      g.grid_min[k] = bodyLS[jbody].grid_min[k];
    }
    g.values = global_grids[bodyLS[jbody].grid_index];
  }
  g.nvalues = g.ngrid[0] * g.ngrid[1] * g.ngrid[2];
}

/* ---------------------------------------------------------------------- */

namespace LAMMPS_NS {
template class FixRigidSmallLSDEMT<FixRigidSmall>;
#ifdef LMP_KOKKOS
template class FixRigidSmallLSDEMT<FixRigidSmallKokkos<LMPDeviceType>>;
#ifdef LMP_KOKKOS_GPU
template class FixRigidSmallLSDEMT<FixRigidSmallKokkos<LMPHostType>>;
#endif
#endif
}
