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

#include "pair_ls_dem.h"

#include "atom.h"
#include "comm.h"
#include "domain.h"
#include "error.h"
#include "fix_rigid_ls_dem.h"
#include "fix_rigid_small_ls_dem.h"
#include "force.h"
#include "group.h"
#include "math_const.h"
#include "math_extra.h"
#include "memory.h"
#include "modify.h"
#include "molecule.h"
#include "neigh_list.h"
#include "neighbor.h"
#include "output.h"
#include "update.h"
#include "utils.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <map>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <vector>

static constexpr char MAXWELL_FIX[] = "LSDEM_MAXWELL";
static constexpr double BIG = 1.0e20;
static constexpr double EPSILON = 1e-12;
// default for "pair_style ls/dem auto": node-node cutoff = factor x largest node spacing
enum { FIXED_CUTOFF, AUTO_CUTOFF, COEFF_CUTOFF };  // values stored in restart files
static constexpr double AUTO_CUT_FACTOR = 2.0;
// Negative input markers are distinct from an explicitly supplied zero cutoff.
static constexpr double INHERIT_CUTOFF = -1.0;
static constexpr double AUTO_COEFF_CUTOFF = -2.0;

using namespace LAMMPS_NS;
using namespace MathConst;

/* ----------------------------------------------------------------------
   largest distance from a node to its nearest neighbor node in a set,
   found by sorting along x and pruning the scan once dx exceeds the best gap
------------------------------------------------------------------------- */

static double max_nearest_node_gap(std::vector<std::array<double, 3>> &p)
{
  const int n = p.size();
  if (n < 2) return 0.0;
  std::sort(p.begin(), p.end());

  double maxgapsq = 0.0;
  for (int a = 0; a < n; a++) {
    double best = -1.0;
    for (int b = a + 1; b < n; b++) {
      const double dx = p[b][0] - p[a][0];
      if ((best >= 0.0) && (dx * dx >= best)) break;
      const double dy = p[b][1] - p[a][1];
      const double dz = p[b][2] - p[a][2];
      const double rsq = dx * dx + dy * dy + dz * dz;
      if ((best < 0.0) || (rsq < best)) best = rsq;
    }
    for (int b = a - 1; b >= 0; b--) {
      const double dx = p[a][0] - p[b][0];
      if ((best >= 0.0) && (dx * dx >= best)) break;
      const double dy = p[a][1] - p[b][1];
      const double dz = p[a][2] - p[b][2];
      const double rsq = dx * dx + dy * dy + dz * dz;
      if ((best < 0.0) || (rsq < best)) best = rsq;
    }
    if (best > 0.0) maxgapsq = MAX(maxgapsq, best);
  }
  return sqrt(maxgapsq);
}

//TODO:
//  add checks for key overflow
//  add checks to rigid/small/ls/dem nbodies < 2bil (or generalize)
//  should watershed be a 2nd toggle and not a memory style? Such that global also creates (but does not communicates) the data?
//    primarily, is it faster than doing the 2nd nlist loop?
//  create a 2nd set of page files and process nlist whenever built to skip far atoms

/* ---------------------------------------------------------------------- */

PairLSDEM::PairLSDEM(LAMMPS *_lmp) : Pair(_lmp),
  cut(nullptr), decayn1(nullptr), decayt1(nullptr), etan(nullptr),
  etan1(nullptr), etat(nullptr),  etat1(nullptr),kn(nullptr),
  knp(nullptr),kt(nullptr), mu(nullptr), fix_rigid(nullptr),
  fix_rigid_small(nullptr)
{
  comm_forward = 7;
  writedata = 1;
  single_enable = 0;
  cutoff_mode = FIXED_CUTOFF;
  auto_cut_factor = AUTO_CUT_FACTOR;
  exact_order = 0;
  contact_build_fast = 1;
  overlap_det = overlap_limit = maxoverlap = 0.0;
  overlap_warned = 0;
  binfo_lastbuild = -1;
  segs_lastbuild = -1;
}

/* ---------------------------------------------------------------------- */

PairLSDEM::~PairLSDEM()
{
  if (fix_maxwell && modify->get_fix_by_id(MAXWELL_FIX) == fix_maxwell)
    modify->delete_fix(MAXWELL_FIX);

  if (allocated) {
    memory->destroy(setflag);
    memory->destroy(cutsq);

    memory->destroy(kn);
    memory->destroy(kt);
    memory->destroy(mu);
    memory->destroy(etan);
    memory->destroy(etat);
    memory->destroy(knp);
    memory->destroy(cut);
    memory->destroy(input_cut);
    memory->destroy(decayn1);
    memory->destroy(etan1);
    memory->destroy(decayt1);
    memory->destroy(etat1);
  }
}

/* ----------------------------------------------------------------------
   store the body of each local and ghost atom with its volume and node area,
   so the contact loops do not repeat the group tests and lookups for every pair
------------------------------------------------------------------------- */

void PairLSDEM::cache_body_info(int ntotal)
{
  int *mask = atom->mask;
  tagint *molecule = atom->molecule;
  int *mybody_large = nullptr, *mybody_small = nullptr;
  const double *large_radii = nullptr;
  double *grain_vol = nullptr, *node_area = nullptr;
  FixRigidSmallLSDEM::BodyLS *bodyLS = nullptr;
  if (fix_rigid) {
    mybody_large = fix_rigid->get_body_array();
    large_radii = fix_rigid->get_grid_radii();
    grain_vol = fix_rigid->get_vol_array();
    node_area = fix_rigid->get_area_array();
  }
  if (fix_rigid_small) {
    mybody_small = fix_rigid_small->get_atom2body_array();
    bodyLS = fix_rigid_small->get_bodyLS_array();
  }

  binfo.resize(ntotal);
  for (int a = 0; a < ntotal; a++) {
    BodyInfo &b = binfo[a];
    if (fix_rigid && (mask[a] & groupbit_large)) {
      const int ib = mybody_large[a];
      b.grp = 2;
      b.bidx = ib;
      b.bID = ib;
      b.off = 0;
      b.radius = (ib >= 0) ? large_radii[ib] : BIG;
      b.vol = (ib >= 0) ? grain_vol[ib] : 0.0;
      b.area = (ib >= 0) ? node_area[ib] : 0.0;
    } else if (fix_rigid_small && (mask[a] & groupbit_small)) {
      const int ib = mybody_small[a];
      b.grp = 1;
      b.bidx = ib;
      b.bID = (int) molecule[a];
      b.off = 1;
      b.radius = (ib >= 0) ? bodyLS[ib].grid_radius : BIG;
      b.vol = (ib >= 0) ? bodyLS[ib].grid_vol : 0.0;
      b.area = (ib >= 0) ? bodyLS[ib].node_area : 0.0;
    } else {
      b.grp = 0;
      b.bidx = -1;
      b.bID = -1;
      b.off = 0;
      b.radius = BIG;
      b.vol = 0.0;
      b.area = 0.0;
    }
  }
}

/* ----------------------------------------------------------------------
   One segment holds the candidate surface nodes of grain B for one node
   of grain A. Rebuild these lists with the neighbor list and reuse them
   between rebuilds to find the closest node (array) or the bin owner
   (watershed). The grain radius plus skin rejects segments that cannot
   reach contact before the next rebuild. Equal-volume grains can choose
   either direction as they move, so store both directions.
------------------------------------------------------------------------- */

void PairLSDEM::build_rep_segments()
{
  const int allnum = list->inum + list->gnum;
  int *ilist = list->ilist;
  int *numneigh = list->numneigh;
  int **firstneigh = list->firstneigh;
  const int ntotal = atom->nlocal + atom->nghost;
  double *special_lj = force->special_lj;
  tagint *tag = atom->tag;

  const int inum = list->inum;
  if ((int) rep_segs.size() < ntotal) rep_segs.resize(ntotal);
  for (int a = 0; a < ntotal; a++) rep_segs[a].clear();

  // a node and another grain without a pair from the neighbor list of a local atom
  //   have no contacts, so only the ones found in those lists are kept,
  //   most pairs of ghost atoms are not

  auto segkey = [](int r, int bid, int off) {
    return ((uint64_t) (uint32_t) r << 32) | ((uint64_t) (uint32_t) bid << 1) | (uint64_t) off;
  };

  // a node farther from the center of the other grain than its bound plus the skin cannot reach
  //   it before the next reneighboring, since nodes and centers move less than half the skin,
  //   so that segment would be skipped at each step (see compute()) and is not built,
  //   unless the node still has shear history with that grain

  double **x = atom->x;
  double **grain_com = atom->xcom;
  int *touch_id = atom->ivector[index_ls_dem_touch_id];
  const double skin = neighbor->skin;
  auto near = [&](int r, int c) {
    const double bnd = binfo[c].radius;
    if ((bnd >= BIG) || (touch_id[r] == binfo[c].bID)) return true;
    if (bnd < 0.0) return false;
    double del[3] = {x[r][0] - grain_com[c][0], x[r][1] - grain_com[c][1],
                     x[r][2] - grain_com[c][2]};
    domain->minimum_image(FLERR, del);
    return del[0] * del[0] + del[1] * del[1] + del[2] * del[2] <= (bnd + skin) * (bnd + skin);
  };

  // All candidate nodes in a group refer to the same opposing grain.
  // Store both outcomes so a rejected group is tested only once as well.
  std::unordered_map<uint64_t, bool> accepted;
  auto classify = [&](int node, int candidate) {
    const auto &body = binfo[candidate];
    auto result = accepted.try_emplace(segkey(node, body.bID, body.off), false);
    if (result.second) result.first->second = near(node, candidate);
  };
  auto is_accepted = [&](int node, const BodyInfo &body) {
    auto it = accepted.find(segkey(node, body.bID, body.off));
    return it != accepted.end() && it->second;
  };
  for (int ii = 0; ii < allnum; ii++) {
    const int i = ilist[ii];
    const BodyInfo &bi = binfo[i];
    if (bi.grp == 0)
      error->one(FLERR, "Atom {} does not belong to a fix rigid ls/dem group", tag[i]);
    int *jlist = firstneigh[i];
    const int jnum = numneigh[i];
    for (int jj = 0; jj < jnum; jj++) {
      int j = jlist[jj];
      if (special_lj[sbmask(j)] == 0) continue;
      j &= NEIGHMASK;
      const BodyInfo &bj = binfo[j];
      if (bj.grp == 0)
        error->one(FLERR, "Atom {} does not belong to a fix rigid ls/dem group", tag[j]);
      if (ii >= inum) continue;
      if (bi.vol <= bj.vol) classify(i, j);
      if (bi.vol >= bj.vol) classify(j, i);
    }
  }

  // pairs in the neighbor lists of local atoms are numbered in the order of the lists,
  //   which is the order the contacts are evaluated in, pairs of ghost atoms get -1

  int ipair = 0;
  for (int ii = 0; ii < allnum; ii++) {
    const int i = ilist[ii];
    const BodyInfo &bi = binfo[i];
    int *jlist = firstneigh[i];
    const int jnum = numneigh[i];
    for (int jj = 0; jj < jnum; jj++) {
      int j = jlist[jj];
      if (special_lj[sbmask(j)] == 0) continue;
      j &= NEIGHMASK;
      const BodyInfo &bj = binfo[j];
      const int sij = (bi.vol <= bj.vol) && is_accepted(i, bj);
      const int sji = (bi.vol >= bj.vol) && is_accepted(j, bi);
      if (!sij && !sji) continue;
      const int key = (ii < inum) ? ipair++ : -1;
      const int tie = (bi.vol == bj.vol);
      if (sij)
        add_rep_candidate(i, bj.bID, bj.off, j, tie, key, 1);
      if (sji)
        add_rep_candidate(j, bi.bID, bi.off, i, tie, key, 0);
    }
  }

  // bound of the grain of the candidates of each segment

  for (int r = 0; r < ntotal; r++)
    for (Seg &seg : rep_segs[r]) {
      const double bnd = binfo[seg.cand[0].idx].radius;
      if (bnd < 0.0)
        seg.bsq = -1.0;
      else
        seg.bsq = (bnd >= BIG) ? BIG : bnd * bnd;
    }
}

/* ---------------------------------------------------------------------- */

void PairLSDEM::add_rep_candidate(int r, int pbody, int poff, int c, int tie, int key,
                                  int rep_owns_pair)
{
  std::vector<Seg> &segs = rep_segs[r];
  const Cand cand = {c, key, rep_owns_pair};
  for (Seg &seg : segs)
    if ((seg.pbody == pbody) && (seg.poff == poff)) {
      // a node may appear more than once with the same tag (periodic images)
      for (const Cand &other : seg.cand)
        if (atom->tag[other.idx] == atom->tag[c]) seg.dup = 1;
      seg.cand.push_back(cand);
      return;
    }
  segs.push_back({pbody, (char) poff, (char) tie, 0, BIG, {cand}});
}

/* ---------------------------------------------------------------------- */

void PairLSDEM::compute(int eflag, int vflag)
{
  double xitmp, yitmp, zitmp, delx, dely, delz, rsq;

  // Currently require:
  //   Newton pair off.
  //   Exclude intramolecule interactions
  // In future, remove restrictions

  if (eflag || vflag)
    ev_setup(eflag, vflag);
  else
    evflag = vflag_fdotr = 0;

  double **x = atom->x;
  tagint *tag = atom->tag;
  // Compare squared distances against the squared cutoff so the closest-node
  // search avoids a sqrt for every neighbour pair (ordering is preserved).
  double maxcutsq = maxcut * maxcut;

  // If the nearest partner changes ranks between neighbor rebuilds, its rank needs
  // the previous contact history from the rank that owns the probing atom.
  comm->forward_comm(this);

  // body info of local and ghost atoms only changes when the neighbor list is rebuilt

  int ntotal = atom->nlocal + atom->nghost;
  if ((neighbor->lastcall != binfo_lastbuild) || ((int) binfo.size() < ntotal)) {
    cache_body_info(ntotal);
    binfo_lastbuild = neighbor->lastcall;
  }

  if (!contact_build_fast) {
    const int nlocal = atom->nlocal;
    double *special_lj = force->special_lj;
    int *ilist = list->ilist;
    int *numneigh = list->numneigh;
    int **firstneigh = list->firstneigh;
    const int inum = list->inum;
    const int allnum = inum + list->gnum;

    contacts.clear();
    wsbins.clear();

    if (watershed_flag == 0) {
      using NodeBodyKey = std::tuple<int, int, int>;
      std::map<NodeBodyKey, std::pair<double, Contact>> min_distances;
      int ipair = 0;

      for (int ii = 0; ii < allnum; ii++) {
        const int i = ilist[ii];
        const BodyInfo &bi = binfo[i];
        if (bi.bidx < 0) continue;
        xitmp = x[i][0];
        yitmp = x[i][1];
        zitmp = x[i][2];
        int *jlist = firstneigh[i];
        const int jnum = numneigh[i];

        for (int jj = 0; jj < jnum; jj++) {
          int j = jlist[jj];
          if (special_lj[sbmask(j)] == 0) continue;
          const int key = (ii < inum) ? ipair++ : -1;
          j &= NEIGHMASK;
          const BodyInfo &bj = binfo[j];
          if (bj.bidx < 0) continue;

          delx = xitmp - x[j][0];
          dely = yitmp - x[j][1];
          delz = zitmp - x[j][2];
          rsq = delx * delx + dely * dely + delz * delz;
          if (rsq > maxcutsq) continue;

          NodeBodyKey mapkey;
          Contact contact;
          if (use_nodes_of_i(i, j, bi.vol, bj.vol)) {
            mapkey = NodeBodyKey(i, bj.bID, bj.off);
            contact = {i, j, 1, key, -1};
          } else {
            mapkey = NodeBodyKey(j, bi.bID, bi.off);
            contact = {i, j, 0, key, -1};
          }

          auto item = min_distances.find(mapkey);
          if ((item == min_distances.end()) || (rsq < item->second.first))
            min_distances[mapkey] = std::make_pair(rsq, contact);
        }
      }

      for (const auto &entry : min_distances)
        if (entry.second.second.key >= 0) contacts.push_back(entry.second.second);

      std::sort(contacts.begin(), contacts.end(), [](const Contact &a, const Contact &b) {
        return a.key < b.key;
      });

      double x_local[3] = {0.0, 0.0, 0.0};
      for (const Contact &ct : contacts) process_contact(ct.i, ct.j, ct.calc, -1, x_local);
    } else {
      using NodeBodyKey = std::tuple<int, int, int>;
      using BodyKey = std::tuple<int, int>;
      std::map<NodeBodyKey, int> found_watershed;
      std::vector<std::map<BodyKey, std::tuple<int, double, double, double>>> saved_bins(ntotal);
      std::vector<std::unordered_set<int>> checked_bins(ntotal);
      double x_local[3];
      int ipair = 0;

      for (int ii = 0; ii < inum; ii++) {
        const int i = ilist[ii];
        const BodyInfo &bi = binfo[i];
        if (bi.bidx < 0) continue;
        int *jlist = firstneigh[i];
        const int jnum = numneigh[i];

        for (int jj = 0; jj < jnum; jj++) {
          int j = jlist[jj];
          if (special_lj[sbmask(j)] == 0) continue;
          const int key = ipair++;
          j &= NEIGHMASK;
          const BodyInfo &bj = binfo[j];
          if (bj.bidx < 0) continue;

          const int calc = use_nodes_of_i(i, j, bi.vol, bj.vol);
          const int inode = calc ? i : j;
          const int ipartner = calc ? j : i;
          const BodyInfo &bp = binfo[ipartner];
          NodeBodyKey node_body_key(inode, bp.bID, bp.off);
          if (found_watershed.find(node_body_key) != found_watershed.end()) continue;

          BodyKey body_key(bp.bID, bp.off);
          auto saved = saved_bins[inode].find(body_key);
          int tmp_bin;
          if (saved == saved_bins[inode].end()) {
            if (bp.grp == 2)
              tmp_bin = fix_rigid->get_bin(inode, ipartner, x_local);
            else
              tmp_bin = fix_rigid_small->get_bin(inode, ipartner, x_local);
            saved_bins[inode][body_key] =
                std::make_tuple(tmp_bin, x_local[0], x_local[1], x_local[2]);
          } else {
            tmp_bin = std::get<0>(saved->second);
            x_local[0] = std::get<1>(saved->second);
            x_local[1] = std::get<2>(saved->second);
            x_local[2] = std::get<3>(saved->second);
          }

          if (checked_bins[ipartner].find(tmp_bin) == checked_bins[ipartner].end()) {
            const int owns = (bp.grp == 2) ? fix_rigid->check_watershed_bin(tmp_bin, ipartner)
                                          : fix_rigid_small->check_watershed_bin(tmp_bin, ipartner);
            if (!owns) continue;
            checked_bins[ipartner].insert(tmp_bin);
          }

          // No need to check cutoff distance, as the node owning the bin is a contact regardless

          found_watershed[node_body_key] = 1;
          contacts.push_back({i, j, calc, key, -1});
          process_contact(i, j, calc, tmp_bin, x_local);
        }
      }
    }

    check_overlap();
    if (vflag_fdotr) virial_fdotr_compute();
    return;
  }

  // candidate nodes on each other grain only change when the neighbor list is rebuilt

  if ((neighbor->lastcall != segs_lastbuild) || ((int) rep_segs.size() < ntotal)) {
    build_rep_segments();
    segs_lastbuild = neighbor->lastcall;
  }

  // Array: find the closest node on each other grain for each node of the grain whose nodes
  //   are used, of equally close nodes the first one wins.
  //   Comparing squared distances (rsq) gives the same closest node as comparing r.
  //   Each pair of the closest node and a node with its tag (periodic images) in the
  //   neighbor list of a local atom is a contact.
  // Watershed: find the bin of the node in the grid of each other grain once, from the
  //   first candidate in the neighbor list of a local atom, each candidate owning that bin
  //   is a contact.
  // The contacts are then evaluated in neighbor list order.
  // With the exact order, the lowest atom index takes the place of the first candidate and
  //   contacts are evaluated in the order of the atom indices of their pair. None of this then
  //   depends on the order of the neighbor list, so pair ls/dem/kk with a neighbor list built
  //   on the device gives the same results bit for bit. It costs some time, so it is optional.

  double **grain_com = atom->xcom;
  int *touch_id = atom->ivector[index_ls_dem_touch_id];
  contacts.clear();
  wsbins.clear();
  for (int irep = 0; irep < ntotal; irep++) {
    std::vector<Seg> &segs = rep_segs[irep];
    if (segs.empty()) continue;
    xitmp = x[irep][0];
    yitmp = x[irep][1];
    zitmp = x[irep][2];
    for (Seg &seg : segs) {
      const int ncand = seg.cand.size();
      int first = 0;
      if (exact_order) {
        // Use the lowest-index candidate from a local neighbor pair.
        first = -1;
        for (int m = 0; m < ncand; m++)
          if (seg.cand[m].key >= 0 && (first < 0 || seg.cand[m].idx < seg.cand[first].idx))
            first = m;
        if (first < 0) continue;
      }
      const int c0 = seg.cand[first].idx;
      if (seg.tie && !use_nodes_of_i(irep, c0, binfo[irep].vol, binfo[c0].vol)) continue;

      // a node beyond the bound of the grain of the candidates has no contact with it, unless
      //   it touched that grain before and its shear history has to be reset
      if (seg.bsq < BIG) {
        double del[3] = {xitmp - grain_com[c0][0], yitmp - grain_com[c0][1],
                         zitmp - grain_com[c0][2]};
        domain->minimum_image(FLERR, del);
        if ((del[0] * del[0] + del[1] * del[1] + del[2] * del[2] > seg.bsq) &&
            (touch_id[irep] != binfo[c0].bID))
          continue;
      }

      if (watershed_flag) {
        while ((first < ncand) && (seg.cand[first].key < 0)) first++;
        if (first == ncand) continue;
        // the grid and watershed of the other grain are found through its body
        if (binfo[seg.cand[first].idx].bidx < 0)
          error->one(FLERR,
                     "Atom {} cannot find atom that owns body, consider increasing the "
                     "communication cutoff",
                     tag[seg.cand[first].idx]);
        WsBin wb;
        if (seg.poff)
          wb.bin = fix_rigid_small->get_bin(irep, seg.cand[first].idx, wb.xl);
        else
          wb.bin = fix_rigid->get_bin(irep, seg.cand[first].idx, wb.xl);
        const int ws = wsbins.size();
        wsbins.push_back(wb);
        for (int m = 0; m < ncand; m++) {
          const Cand &cand = seg.cand[m];
          if (cand.key < 0) continue;
          const int owns = seg.poff ? fix_rigid_small->check_watershed_bin(wb.bin, cand.idx)
                                    : fix_rigid->check_watershed_bin(wb.bin, cand.idx);
          if (!owns) continue;
          add_contact(irep, cand, ws);
          // each bin is owned by one node of the grain, so without periodic images of
          //   a node among the candidates no other candidate can own it
          if (!seg.dup) break;
        }
        continue;
      }

      int win = -1;
      double minrsq = 0.0;
      for (int m = 0; m < ncand; m++) {
        const int c = seg.cand[m].idx;
        delx = xitmp - x[c][0];
        dely = yitmp - x[c][1];
        delz = zitmp - x[c][2];
        rsq = delx * delx + dely * dely + delz * delz;
        if (rsq > maxcutsq) continue;
        if ((win < 0) || (rsq < minrsq) ||
            (exact_order && (rsq == minrsq) && (c < seg.cand[win].idx))) {
          minrsq = rsq;
          win = m;
        }
      }
      if (win < 0) continue;
      if (seg.dup) {
        const tagint wtag = tag[seg.cand[win].idx];
        for (const Cand &cand : seg.cand)
          if (tag[cand.idx] == wtag) add_contact(irep, cand, -1);
      } else {
        add_contact(irep, seg.cand[win], -1);
      }
    }
  }
  if (exact_order)
    std::sort(contacts.begin(), contacts.end(), [](const Contact &a, const Contact &b) {
      return (a.i < b.i) || ((a.i == b.i) && (a.j < b.j));
    });
  else
    std::sort(contacts.begin(), contacts.end(),
              [](const Contact &a, const Contact &b) { return a.key < b.key; });

  double x_local[3];
  for (const Contact &ct : contacts) {
    if (ct.ws < 0) {
      x_local[0] = x_local[1] = x_local[2] = 0.0;
      process_contact(ct.i, ct.j, ct.calc, -1, x_local);
    } else {
      const WsBin &wb = wsbins[ct.ws];
      x_local[0] = wb.xl[0];
      x_local[1] = wb.xl[1];
      x_local[2] = wb.xl[2];
      process_contact(ct.i, ct.j, ct.calc, wb.bin, x_local);
    }
  }

  check_overlap();
  if (vflag_fdotr) virial_fdotr_compute();
}

/* ----------------------------------------------------------------------
   contact model for one node of grain i (calc_force_of_i_on_j = 1) or of grain j (0)
   touching the level set of the other grain, applies the force and torque to
   atom i and, if it is a local atom, to atom j
   tmp_bin and x_local are the watershed bin and grid position (tmp_bin = -1 for array)
------------------------------------------------------------------------- */

void PairLSDEM::process_contact(int i, int j, int calc_force_of_i_on_j, int tmp_bin,
                                double *x_local)
{
  int itype, jtype, ibody, jbody, ibodyID, jbodyID;
  double xitmp, yitmp, zitmp, xjtmp, yjtmp, zjtmp, u;
  double vxitmp, vyitmp, vzitmp, vxjtmp, vyjtmp, vzjtmp;
  double icomx, icomy, icomz, jcomx, jcomy, jcomz;
  double iomegax, iomegay, iomegaz, jomegax, jomegay, jomegaz, spin_norm;
  double normal[3], fn_mag, fpair[3], contact_point[3], lever[3], torque_pair[3];
  double fs_tmp[3], fs_mag, fs_max, fs_mag_trial, k[3], term1[3];
  double tangent[3], shear_incr, v_rel[3], v_rel_t[3], v_rel_n_mag, v_rel_t_mag, v_rel_t_mag_inv;
  double normal_old[3], fs_mag_add, areai, areaj;

  double **x = atom->x;
  double **v = atom->v;
  double **f = atom->f;
  double **torque = atom->torque;
  double **n = atom->darray[index_ls_dem_n];
  double **fs = atom->darray[index_ls_dem_fs];
  int *touch_id = atom->ivector[index_ls_dem_touch_id];
  double *fn1 = fix_maxwell ? atom->dvector[index_ls_dem_fn1] : nullptr;
  double **fs1 = fix_maxwell ? atom->darray[index_ls_dem_fs1] : nullptr;
  tagint *tag = atom->tag;
  int *type = atom->type;
  int nlocal = atom->nlocal;
  int newton_pair = force->newton_pair;
  double dt = update->dt;
  double **grain_com = atom->xcom;
  double **grain_omega = atom->omega;

  // the forces of the setup of a run are computed again at the same step,
  //   so the contact history must not advance then, as in the granular pair styles
  const bool history_update = (update->setupflag == 0);

  itype = type[i];
  jtype = type[j];
  xitmp = x[i][0];
  yitmp = x[i][1];
  zitmp = x[i][2];
  vxitmp = v[i][0];
  vyitmp = v[i][1];
  vzitmp = v[i][2];
  icomx = grain_com[i][0];
  icomy = grain_com[i][1];
  icomz = grain_com[i][2];
  iomegax = grain_omega[i][0];
  iomegay = grain_omega[i][1];
  iomegaz = grain_omega[i][2];
  ibody = binfo[i].bidx;
  ibodyID = binfo[i].bID;
  areai = binfo[i].area;
  jbody = binfo[j].bidx;
  jbodyID = binfo[j].bID;
  areaj = binfo[j].area;

  // ghosts may not find bodytag if comm distance too small
  if (ibody < 0)
    error->one(
        FLERR,
        "Atom {} cannot find atom that owns body, consider increasing the communication cutoff",
        tag[i]);
  if (jbody < 0)
    error->one(
        FLERR,
        "Atom {} cannot find atom that owns body, consider increasing the communication cutoff",
        tag[j]);

  // Evaluate the level set of the other grain (par) at the node used (ni), one call for
  // both directions. Force magnitude and direction go i -> j by definition.
  // Level set is by definition negative inside the particle,
  // so swap the sign to get the overlap distance.
  const int ni = calc_force_of_i_on_j ? i : j;
  const int par = calc_force_of_i_on_j ? j : i;
  if (binfo[par].grp == 2)
    u = -fix_rigid->get_ls_value(ni, par, tmp_bin, normal, x_local);
  else if (binfo[par].grp == 1)
    u = -fix_rigid_small->get_ls_value(ni, par, tmp_bin, normal, x_local);
  else
    error->one(FLERR, "Atom {} does not belong to a fix rigid ls/dem group", tag[par]);

  // Resolve the direction-dependent quantities once, so the rest of the contact
  // path is free of calc_force_of_i_on_j branches. We always use the node on the
  // chosen grain (ni), its stored history (fs_ni, n_ni, fn1[ni], fs1[ni]) and node
  // area (narea), and the body it is touching (partner_body). The stored shear and
  // normal vectors are kept in the node's own i->j frame, so when we use node j we
  // flip their sign (hsign = -1) on both read and write.
  const double hsign = calc_force_of_i_on_j ? 1.0 : -1.0;
  const double narea = calc_force_of_i_on_j ? areai : areaj;
  const int partner_body = calc_force_of_i_on_j ? jbodyID : ibodyID;
  double *fs_ni = fs[ni];
  double *n_ni = n[ni];

  // No adhesion, cohesion, or ranged forces.
  if (u <= 0) {
    // Reset shear force if no contact
    // If i and j are not a shear-interacting pair, it will skip the reset
    if (history_update && (touch_id[ni] == partner_body)) {
      touch_id[ni] = -1;
      fs_ni[0] = 0.0;
      fs_ni[1] = 0.0;
      fs_ni[2] = 0.0;
      n_ni[0] = 0.0;
      n_ni[1] = 0.0;
      n_ni[2] = 0.0;
      if (fix_maxwell) {
        fn1[ni] = 0.0;
        std::fill_n(fs1[ni], 3, 0.0);
      }
    }
    // Skip force calculation
    return;
  } else {    // Physical contact!!
    maxoverlap = MAX(maxoverlap, u);
    // These per-neighbour quantities are only needed once contact is
    // confirmed, so they are loaded here instead of for every neighbour pair.
    xjtmp = x[j][0];
    yjtmp = x[j][1];
    zjtmp = x[j][2];
    vxjtmp = v[j][0];
    vyjtmp = v[j][1];
    vzjtmp = v[j][2];
    jcomx = grain_com[j][0];
    jcomy = grain_com[j][1];
    jcomz = grain_com[j][2];
    jomegax = grain_omega[j][0];
    jomegay = grain_omega[j][1];
    jomegaz = grain_omega[j][2];

    // Compute contact point, correct normal if needed.
    // The normal returned for node i points away from j, so it is negated to point
    // i->j; for node j it already points i->j. After this, normal points i->j in
    // both cases, and the contact point uses the chosen node's position.
    const double nsign = calc_force_of_i_on_j ? -1.0 : 1.0;
    normal[0] *= nsign;
    normal[1] *= nsign;
    normal[2] *= nsign;
    const double npos0 = calc_force_of_i_on_j ? xitmp : xjtmp;
    const double npos1 = calc_force_of_i_on_j ? yitmp : yjtmp;
    const double npos2 = calc_force_of_i_on_j ? zitmp : zjtmp;
    contact_point[0] = npos0 - 0.5 * u * hsign * normal[0];
    contact_point[1] = npos1 - 0.5 * u * hsign * normal[1];
    contact_point[2] = npos2 - 0.5 * u * hsign * normal[2];
  }

  // Hoist the pairwise coefficients (constant for this i-j type pair) into
  // locals. They are read several times below, so this avoids repeated
  // two-level array indexing in the contact path.
  const double knij = kn[itype][jtype];
  const double ktij = kt[itype][jtype];
  const double muij = mu[itype][jtype];
  const double knpij = knp[itype][jtype];
  const double etanij = etan[itype][jtype];
  const double etatij = etat[itype][jtype];
  const double etan1ij = etan1[itype][jtype];
  const double decayn1ij = decayn1[itype][jtype];
  const double etat1ij = etat1[itype][jtype];
  const double decayt1ij = decayt1[itype][jtype];

  ///////////////////
  // Normal stress //
  ///////////////////

  // Elastic spring
  // With positive penetration distance u
  if (fabs(knpij) < EPSILON) {
    fn_mag = knij * u;
  } else {
    fn_mag = knij * pow(u, knpij);
  }

  // Relative velocity at the grain surface at the half step t + 0.5*dt.
  // Note: The velocity at the node due to an angular velocity of the grain around its
  // centre of mass is already included, so the difference of linear velocities suffices.
  v_rel[0] = vxitmp - vxjtmp;
  v_rel[1] = vyitmp - vyjtmp;
  v_rel[2] = vzitmp - vzjtmp;

  // Relative velocity in normal direction with sign (positive for approach)
  v_rel_n_mag = MathExtra::dot3(v_rel, normal);

  // Viscous damping or dashpot (parallel)
  if (etanij > 0.0) { fn_mag += etanij * v_rel_n_mag; }

  // Maxwell arm (1st, parallel, only repulsive)
  if (etan1ij > 0.0) {    // preprocessing guarantees that decayn1 > 0 if etan1 > 0
    const double fn1_new =
        history_update ? decayn1ij * fn1[ni] + etan1ij * (1.0 - decayn1ij) * v_rel_n_mag : fn1[ni];
    if (history_update) fn1[ni] = fn1_new;
    fn_mag += fn1_new;
    // Maxwell arm (2nd)
    // fn2[ni] = decayn2ij * fn2[ni] + etan2ij * (1.0 - decayn2ij) * v_rel_n_mag;
    // fn_mag += fn2[ni];
  }

  // Only repulsive, do not allow tensile force without explicit bonding / cohesion
  fn_mag = MAX(fn_mag, 0.0);

  // The pair force vector should point j->i because of repulsion.
  // With normal n (i->j), we have: F_{j on i} = f(ls_value) = - fn_mag * n.
  fpair[0] = -fn_mag * normal[0];
  fpair[1] = -fn_mag * normal[1];
  fpair[2] = -fn_mag * normal[2];

  ////////////////////
  // Tangent stress //
  ////////////////////

  // Tangent force only exists if mu > 0 and kt > 0
  //if ( (kt[itype][jtype] > 0) && (mu[itype][jtype] > 0) ){
  // DvdH: Grains without friction are silly, so I took out this check.

  // Check if the pair is valid for shear history calculation
  // Initialise if no contact
  if (touch_id[ni] == -1) {
    if (history_update) touch_id[ni] = partner_body;
  } else if (touch_id[ni] != partner_body) {
    if (comm->me == 0) {
      tagint node_tag = calc_force_of_i_on_j ? tag[i] : tag[j];
      int node_body = calc_force_of_i_on_j ? ibodyID : jbodyID;
      tagint partner_tag = calc_force_of_i_on_j ? tag[j] : tag[i];
      error->warning(FLERR,
                     "Shear history of node {} on grain {} penetrating node {} on {} cannot be "
                     "computed at step {}",
                     node_tag, node_body, partner_tag, partner_body, update->ntimestep);
    }
  }

  // Get old elastic shear stress and old node normal.
  // The stored vectors are in the node's i->j frame; flip sign when using node j.
  fs_tmp[0] = hsign * fs_ni[0];
  fs_tmp[1] = hsign * fs_ni[1];
  fs_tmp[2] = hsign * fs_ni[2];
  normal_old[0] = hsign * n_ni[0];
  normal_old[1] = hsign * n_ni[1];
  normal_old[2] = hsign * n_ni[2];

  // Maxwell traction of the tangential arm, rotated and advanced in a copy
  //   so that the stored history does not change in the setup
  double fs1_tmp[3] = {0.0, 0.0, 0.0};
  if (etat1ij > 0.0) MathExtra::copy3(fs1[ni], fs1_tmp);

  // Adjust fs_tmp to account for rotation of the contact normal and plane.
  if (MathExtra::lensq3(normal_old) > 0.0) {    // len3 > 0, but without the sqrt
    // Account for tilt. This is an exact correction over rotation of the normal
    // from the previous to the current time step.
    MathExtra::cross3(normal_old, normal, k);    // n_old x n_new

    // Account for spin. This is an approximation using the half-step angular
    // velocities. We rotate about the OLD normal so that, together with the
    // tilt, the additive reconstruction matches the spin-then-tilt rotation.
    // spin_norm = dt*(omega_avg . n_old) = dt*|omega_sp| (signed).
    spin_norm = 0.5 * dt *
        ((iomegax + jomegax) * normal_old[0] + (iomegay + jomegay) * normal_old[1] +
         (iomegaz + jomegaz) * normal_old[2]);    // 0.5*dt*(omegai+omegaj) \dot n_old

    // First Baker-Campbell-Hausdorff corrective term for the non-commutativity
    // of the spin and tilt rotations: -0.5*|omega_sp|*dt*(n_old x (n_old x n_new)).
    // The non-commutativity error dominates and only manifests itself in the tilt.
    MathExtra::cross3(normal_old, k, term1);    // n_old x (n_old x n_new)
    double bch_coef = -0.5 * fabs(spin_norm);
    k[0] += spin_norm * normal_old[0] + bch_coef * term1[0];
    k[1] += spin_norm * normal_old[1] + bch_coef * term1[1];
    k[2] += spin_norm * normal_old[2] + bch_coef * term1[2];

    // Applying the rotation with the unnormalised Rodrigues formula:
    //   k already carries axis * sin(theta), so neither the axis nor the cross term needs normalising
    //   and (1 - cos) / sin^2 = 1 / (1 + cos) avoids small-angle cancellation
    //   fs_rot = fs cos + (k x fs) + k (k . fs) / (1 + cos), with cos = sqrt(1 - |k|^2)
    double sinsq = MathExtra::lensq3(k);    // sin^2(theta) = |k|^2
    if (sinsq > EPSILON * EPSILON) {        // Don't apply rotation if magnitude is tiny
      const double costheta = sqrt(MAX(1.0 - sinsq, 0.0));
      const double inv_one_plus_cos = 1.0 / (1.0 + costheta);
      auto rotate = [&](double *traction) {
        MathExtra::cross3(k, traction, term1);
        const double term2 = MathExtra::dot3(k, traction) * inv_one_plus_cos;
        traction[0] = traction[0] * costheta + term1[0] + k[0] * term2;
        traction[1] = traction[1] * costheta + term1[1] + k[1] * term2;
        traction[2] = traction[2] * costheta + term1[2] + k[2] * term2;
      };
      rotate(fs_tmp);
      if (etat1ij > 0.0) rotate(fs1_tmp);
    }
  }

  // Relative velocity in tangential direction
  v_rel_t[0] = v_rel[0] - v_rel_n_mag * normal[0];
  v_rel_t[1] = v_rel[1] - v_rel_n_mag * normal[1];
  v_rel_t[2] = v_rel[2] - v_rel_n_mag * normal[2];
  v_rel_t_mag = MathExtra::len3(v_rel_t);
  // We note that this way of calculating the shear velocity is an approximation.
  // The error lies mainly in the fact that the velocity difference was computed
  // between the surface nodes, meaning that there is a small arm length that has
  // not been accounted for. As a consequence, this breaks objectivity since v_rel_t
  // will increase with the rigid body rotation omega_b. The extra arm length does
  // not unjustifiably increase v_rel_t in the absence of rigid body motion, since
  // the surface can indeed be said to move at omega x R.

  // Tangent normal
  if (v_rel_t_mag > EPSILON) {
    v_rel_t_mag_inv = 1.0 / v_rel_t_mag;
    tangent[0] = v_rel_t[0] * v_rel_t_mag_inv;
    tangent[1] = v_rel_t[1] * v_rel_t_mag_inv;
    tangent[2] = v_rel_t[2] * v_rel_t_mag_inv;
  } else {
    // Backup: Use old shear force direction as tangent.
    double norm = MathExtra::len3(fs_tmp);
    if (norm != 0) {
      v_rel_t_mag_inv = 1.0 / norm;
    } else {
      v_rel_t_mag_inv = 0.0;
    }
    tangent[0] = fs_tmp[0] * v_rel_t_mag_inv;
    tangent[1] = fs_tmp[1] * v_rel_t_mag_inv;
    tangent[2] = fs_tmp[2] * v_rel_t_mag_inv;
  }

  // Elastic spring shear stress increment, none if the history does not advance
  shear_incr = history_update ? ktij * v_rel_t_mag * dt : 0.0;

  // New elastic force
  fs_tmp[0] -= shear_incr * tangent[0];
  fs_tmp[1] -= shear_incr * tangent[1];
  fs_tmp[2] -= shear_incr * tangent[2];
  fs_mag_trial = MathExtra::len3(fs_tmp);

  // Coulomb limit
  fs_max = muij * fn_mag;

  // Perfectly plastic Coulomb friction criterion
  fs_mag = std::min(fs_max, fs_mag_trial);

  // Final shear or tangential stress
  if (fs_mag_trial > EPSILON) {
    fs_tmp[0] = fs_mag * (fs_tmp[0] / fs_mag_trial);
    fs_tmp[1] = fs_mag * (fs_tmp[1] / fs_mag_trial);
    fs_tmp[2] = fs_mag * (fs_tmp[2] / fs_mag_trial);
  }

  // Update saved elastic shear stress and normal (back into the node's i->j frame)
  if (history_update) {
    fs_ni[0] = hsign * fs_tmp[0];
    fs_ni[1] = hsign * fs_tmp[1];
    fs_ni[2] = hsign * fs_tmp[2];
    n_ni[0] = hsign * normal[0];
    n_ni[1] = hsign * normal[1];
    n_ni[2] = hsign * normal[2];
  }

  // Placeholder for viscous and viscoelastic stress components
  fs_mag_add = 0.0;

  // Viscous damping or dashpot (parallel, allowed in any direction)
  if (etatij > 0) { fs_mag_add += etatij * v_rel_t_mag; }

  // Maxwell arm (1st, parallel)
  if (etat1ij > 0.0) {    // preprocessing guarantees that decayt1 > 0 if etat1 > 0
    // The stored traction acts on the history node; v_rel_t is the slip of i relative to j.
    // The stored traction (rotated with the contact plane above) is only advanced and
    //   saved if the history advances, otherwise it applies as it is.
    const double signed_drive = hsign * etat1ij * (1.0 - decayt1ij);
    for (int c = 0; c < 3; ++c) {
      if (history_update) fs1_tmp[c] = decayt1ij * fs1_tmp[c] - signed_drive * v_rel_t[c];
      fs_tmp[c] += hsign * fs1_tmp[c];
    }
    if (history_update) MathExtra::copy3(fs1_tmp, fs1[ni]);
    // Maxwell arm (2nd)
    // After rotating fs2[ni] with the contact plane, for each component c:
    // fs2[ni][c] = decayt2ij * fs2[ni][c] - hsign * etat2ij * (1.0 - decayt2ij) * v_rel_t[c];
    // fs_tmp[c] += hsign * fs2[ni][c];
  }

  // Add potential viscous and viscoelastic components to shear stress (repulsive again)
  fs_tmp[0] -= fs_mag_add * tangent[0];
  fs_tmp[1] -= fs_mag_add * tangent[1];
  fs_tmp[2] -= fs_mag_add * tangent[2];
  // Update trial shear stress magnitude
  fs_mag_trial = MathExtra::len3(fs_tmp);

  // Re-apply plastic Coulomb friction criterion
  fs_mag = std::min(fs_max, fs_mag_trial);

  if (fs_mag > 0 && fs_mag_trial != 0) {
    // Final shear or tangential stress
    fs_tmp[0] = fs_mag * (fs_tmp[0] / fs_mag_trial);
    fs_tmp[1] = fs_mag * (fs_tmp[1] / fs_mag_trial);
    fs_tmp[2] = fs_mag * (fs_tmp[2] / fs_mag_trial);
    // Add shear stress to the pair force stress
    fpair[0] += fs_tmp[0];
    fpair[1] += fs_tmp[1];
    fpair[2] += fs_tmp[2];
  }

  //} // Check if kt > 0 and mu > 0

  //////////////////////////////
  // Total forces and torques //
  //////////////////////////////

  // Multiply by node area to make the force independent of discretisation (fpair was a stress)
  fpair[0] *= narea;
  fpair[1] *= narea;
  fpair[2] *= narea;

  // Force on grain i
  f[i][0] += fpair[0];
  f[i][1] += fpair[1];
  f[i][2] += fpair[2];

#ifndef NDEBUG
  if (std::isnan(fpair[0]) || std::isnan(fpair[1]) || std::isnan(fpair[2]))
    error->one(FLERR,
               "Bad force calculated between atoms {} {} on bodies {} {} with overlap {} and "
               "normal {} {} {}\n",
               tag[i], tag[j], ibody, jbody, u, normal[0], normal[1], normal[2]);
#endif

  // Lever arm on grain i
  lever[0] = contact_point[0] - icomx;
  lever[1] = contact_point[1] - icomy;
  lever[2] = contact_point[2] - icomz;
  // Account for PBCs
  domain->minimum_image(FLERR, lever);

  // Compute torque
  MathExtra::cross3(lever, fpair, torque_pair);

  // Apply torques on grain i
  torque[i][0] += torque_pair[0];
  torque[i][1] += torque_pair[1];
  torque[i][2] += torque_pair[2];

#ifndef NDEBUG
  if (std::isnan(torque_pair[0]) || std::isnan(torque_pair[1]) || std::isnan(torque_pair[2]))
    error->one(FLERR,
               "Bad torque calculated between atoms {} {} on bodies {} {} with overlap {} and "
               "normal {} {} {}\n",
               tag[i], tag[j], ibody, jbody, u, normal[0], normal[1], normal[2]);
#endif

  // Virial of the contact split at the contact point: node i gets (x_i - contact point) x F
  //   and node j gets (contact point - x_j) x F, with F the force on i, each on the rank that
  //   owns it. The sum is (x_i - x_j) x F, as the constraint virial of the rigid fixes uses the
  //   atom positions, and per grain the centroid stress sums to the contact point stress.
  if (evflag) {
    const double deli[3] = {x[i][0] - contact_point[0], x[i][1] - contact_point[1],
                            x[i][2] - contact_point[2]};
    const double delj[3] = {contact_point[0] - x[j][0], contact_point[1] - x[j][1],
                            contact_point[2] - x[j][2]};
    const double vi[6] = {deli[0] * fpair[0], deli[1] * fpair[1], deli[2] * fpair[2],
                          deli[0] * fpair[1], deli[0] * fpair[2], deli[1] * fpair[2]};
    const double vj[6] = {delj[0] * fpair[0], delj[1] * fpair[1], delj[2] * fpair[2],
                          delj[0] * fpair[1], delj[0] * fpair[2], delj[1] * fpair[2]};
    if (vflag_global) {
      for (int n = 0; n < 6; n++) virial[n] += vi[n];
      if (j < nlocal)
        for (int n = 0; n < 6; n++) virial[n] += vj[n];
    }
    if (vflag_atom) {
      for (int n = 0; n < 6; n++) vatom[i][n] += vi[n];
      if (j < nlocal)
        for (int n = 0; n < 6; n++) vatom[j][n] += vj[n];
    }
  }

  // Mirror forces and torques on grain j
  if (newton_pair || j < nlocal) {    // Need to check this again if we end up enabling newton_pair
    MathExtra::negate3(fpair);        // Sign swap
    f[j][0] += fpair[0];
    f[j][1] += fpair[1];
    f[j][2] += fpair[2];

    lever[0] = contact_point[0] - jcomx;
    lever[1] = contact_point[1] - jcomy;
    lever[2] = contact_point[2] - jcomz;
    domain->minimum_image(FLERR, lever);

    MathExtra::cross3(lever, fpair, torque_pair);

    torque[j][0] += torque_pair[0];
    torque[j][1] += torque_pair[1];
    torque[j][2] += torque_pair[2];
  }
}

/* ----------------------------------------------------------------------
   return true if the nodes of atom i's grain should probe the level set of atom j's grain
   use the smaller grain, if volumes are tied use the grain with the lower body ID
     body IDs do not change during a run, unlike the direction between the grain centers,
     which can flip for nearly aligned grains (e.g. stacked ones) and with it the contact
     from the nodes of one grain to those of the other, causing a jump of the force
   the direction between the centers is only used if the body IDs are the same as well
------------------------------------------------------------------------- */

bool PairLSDEM::use_nodes_of_i(int i, int j, double ivol, double jvol) const
{
  if (ivol != jvol) return ivol < jvol;

  const BodyInfo &bi = binfo[i];
  const BodyInfo &bj = binfo[j];
  if (bi.off != bj.off) return bi.off < bj.off;
  if (bi.bID != bj.bID) return bi.bID < bj.bID;

  double **xcom = atom->xcom;
  double del[3];
  MathExtra::sub3(xcom[j], xcom[i], del);
  domain->minimum_image(FLERR, del);

  static constexpr double EPS_TIE = 1.0e-12;
  if (del[0] > EPS_TIE) return true;
  if (del[0] < -EPS_TIE) return false;
  if (del[1] > EPS_TIE) return true;
  if (del[1] < -EPS_TIE) return false;
  return del[2] > 0.0;
}

/* ----------------------------------------------------------------------
   allocate all arrays
------------------------------------------------------------------------- */

void PairLSDEM::allocate()
{
  allocated = 1;
  const int np1 = atom->ntypes + 1;

  memory->create(setflag, np1, np1, "pair:setflag");
  for (int i = 1; i < np1; i++)
    for (int j = i; j < np1; j++) setflag[i][j] = 0;

  memory->create(cutsq, np1, np1, "pair:cutsq");

  memory->create(kn, np1, np1, "pair:kn");
  memory->create(kt, np1, np1, "pair:kt");
  memory->create(mu, np1, np1, "pair:mu");
  memory->create(etan, np1, np1, "pair:etan");
  memory->create(etat, np1, np1, "pair:etat");
  memory->create(knp, np1, np1, "pair:knp");
  memory->create(cut, np1, np1, "pair:cut");
  memory->create(input_cut, np1, np1, "pair:input_cut");
  memory->create(decayn1, np1, np1, "pair:decayn1");
  memory->create(etan1, np1, np1, "pair:etan1");
  memory->create(decayt1, np1, np1, "pair:decayt1");
  memory->create(etat1, np1, np1, "pair:etat1");
}

/* ----------------------------------------------------------------------
   global settings
------------------------------------------------------------------------- */

void PairLSDEM::settings(int narg, char **arg)
{
  exact_order = 0;
  contact_build_fast = 1;
  cutoff_mode = COEFF_CUTOFF;
  auto_cut_factor = AUTO_CUT_FACTOR;
  maxcut = -1.0;
  int iarg = 0;
  if (narg && strcmp(arg[0], "auto") == 0) {
    cutoff_mode = AUTO_CUTOFF;
    iarg++;
    if (iarg < narg && utils::is_double(arg[iarg])) {
      auto_cut_factor = utils::numeric(FLERR, arg[iarg], false, lmp);
      if (auto_cut_factor <= 0.0)
        error->all(FLERR, "The pair ls/dem auto cutoff factor {} must be positive",
                   auto_cut_factor);
      if ((auto_cut_factor <= 1.0) && (comm->me == 0))
        error->warning(FLERR,
                       "A pair ls/dem auto cutoff factor of {} does not exceed the node "
                       "spacing, so contacts may be missed",
                       auto_cut_factor);
      iarg++;
    }
  } else if (narg && utils::is_double(arg[0])) {
    cutoff_mode = FIXED_CUTOFF;
    maxcut = utils::numeric(FLERR, arg[iarg++], false, lmp);
    if (maxcut <= 0.0) error->all(FLERR, "Pair ls/dem cutoff must be positive");
  }

  while (iarg < narg) {
    if (strcmp(arg[iarg], "order") == 0) {
      if (iarg + 2 > narg) utils::missing_cmd_args(FLERR, "pair_style ls/dem order", error);
      if (strcmp(arg[iarg + 1], "exact") == 0) exact_order = 1;
      else if (strcmp(arg[iarg + 1], "list") == 0) exact_order = 0;
      else error->all(FLERR, "Unknown pair_style ls/dem order {}", arg[iarg + 1]);
      iarg += 2;
      continue;
    }
    if (strcmp(arg[iarg], "method") == 0) {
      if (iarg + 2 > narg) utils::missing_cmd_args(FLERR, "pair_style ls/dem method", error);
      iarg++;
    }
    if (strcmp(arg[iarg], "fast") == 0) {
      contact_build_fast = 1;
    } else if (strcmp(arg[iarg], "transparent") == 0) {
      contact_build_fast = 0;
    } else {
      error->all(FLERR, "Unknown pair_style ls/dem option {}", arg[iarg]);
    }
    iarg++;
  }

  if (force->newton_pair)
    error->all(FLERR, "Temporarily do not support newton pair on with LS/DEM");
}

/* ----------------------------------------------------------------------
   set coeffs for one or more type pairs
------------------------------------------------------------------------- */

void PairLSDEM::coeff(int narg, char **arg)
{
  if (narg < 8 || narg > 13)
    error->all(FLERR, "Incorrect number of args for pair coefficients");
  if (!allocated) allocate();

  int ilo, ihi, jlo, jhi;
  utils::bounds(FLERR, arg[0], 1, atom->ntypes, ilo, ihi, error);
  utils::bounds(FLERR, arg[1], 1, atom->ntypes, jlo, jhi, error);

  double kn_0 = utils::numeric(FLERR, arg[2], false, lmp);
  double kt_0 = utils::numeric(FLERR, arg[3], false, lmp);
  double mu_0 = utils::numeric(FLERR, arg[4], false, lmp);
  double etan_0 = utils::numeric(FLERR, arg[5], false, lmp);
  double etat_0 = utils::numeric(FLERR, arg[6], false, lmp);
  double knp_0 = utils::numeric(FLERR, arg[7], false, lmp);
  // Maxwell arms take two coefficients each. An additional argument before
  // the arms specifies the cutoff; an omitted cutoff inherits the style default.
  const int first_arm = 8 + narg % 2;
  double cut_one = INHERIT_CUTOFF;
  if (first_arm == 9) {
    if (strcmp(arg[8], "auto") == 0) cut_one = AUTO_COEFF_CUTOFF;
    else {
      cut_one = utils::numeric(FLERR, arg[8], false, lmp);
      if (cut_one < 0.0) error->all(FLERR, "Pair ls/dem coefficient cutoff must be nonnegative");
    }
  }

  double kn_1, kt_1, etan_1, etat_1;
  if (narg > first_arm) {
    kn_1 = utils::numeric(FLERR, arg[first_arm], false, lmp);
    etan_1 = utils::numeric(FLERR, arg[first_arm + 1], false, lmp);
  }

  if (narg > first_arm + 2) {
    kt_1 = utils::numeric(FLERR, arg[first_arm + 2], false, lmp);
    etat_1 = utils::numeric(FLERR, arg[first_arm + 3], false, lmp);
  }

  if (kn_0 < 0.0) error->all(FLERR, "The normal stiffness {} must be postitive", kn_0);
  if (kt_0 < 0.0) error->all(FLERR, "The tangential stiffness {} must be postitive", kt_0);
  if (mu_0 < 0.0) error->all(FLERR, "The friction coefficient {} must be postitive", mu_0);
  if (etan_0 < 0.0) error->all(FLERR, "The normal damping {} must be postitive", etan_0);
  if (etat_0 < 0.0) error->all(FLERR, "The tangential damping {} must be postitive", etat_0);

  // Values of knp_0 can be both positive and negative.
  if (narg > first_arm) {
    if (kn_1 < 0.0) error->all(FLERR, "The extra maxwell normal stiffness {} must be postitive", kn_1);
    if (etan_1 < 0.0) error->all(FLERR, "The extra maxwell normal damping {} must be postitive", etan_1);
    // If active, neither k or eta in a Maxwell arm are allowed to be zero. Check if both zero or both positive.
    if ((kn_1 == 0.0) || (etan_1 == 0.0)) {
      error->all(FLERR, "Maxwell arm requires normal stiffness k and damping eta to both be positive");
    }
  }

  if (narg > first_arm + 2) {
    if (kt_1 < 0.0) error->all(FLERR, "The extra maxwell tangential stiffness {} must be postitive", kt_1);
    if (etat_1 < 0.0) error->all(FLERR, "The extra maxwell tangential damping {} must be postitive", etat_1);
    if ((kt_1 == 0.0) || (etat_1 == 0.0)) {
      error->all(FLERR, "Maxwell arm requires tangential stiffness k and damping eta to both be positive");
    }
  }

  // Determine contact model type, this pre-computed flag helps evaluate branching
  // conditions more economically
  // int mode = 0; // Default mode: purely elastic
  // if ((etan_0 > 0.0) || (etat_0 > 0.0)){
  //   mode = 1; // Elastic + parallel viscous damping
  // }
  // if ((kn_1 > 0.0) || (etan_1 > 0.0) || (kt_1 > 0.0) || (etat_1 > 0.0)){
  //   mode = 2; // Generalised Maxwell solid
  // }
  // Neither k or eta in a Maxwell arm are allowed to be zero.

  // Need a check for dt staying constant. If it changes, decayn1 and decayt1 need to be recomputed.

  double dt = update->dt;
  int count = 0;
  for (int i = ilo; i <= ihi; i++) {
    for (int j = MAX(jlo, i); j <= jhi; j++) {
      kn[i][j] = kn_0;
      kt[i][j] = kt_0;
      mu[i][j] = mu_0;
      etan[i][j] = etan_0;
      etat[i][j] = etat_0;
      knp[i][j] = knp_0;
      input_cut[i][j] = cut_one;

      if (narg > first_arm) {
        decayn1[i][j] = exp(-dt * kn_1 / etan_1);
        etan1[i][j] = etan_1;
      } else {
        decayn1[i][j] = 0.0;
        etan1[i][j] = 0.0;
      }
      if (narg > first_arm + 2) {
        decayt1[i][j] = exp(-dt * kt_1 / etat_1);
        etat1[i][j] = etat_1;
      } else {
        decayt1[i][j] = 0.0;
        etat1[i][j] = 0.0;
      }

      setflag[i][j] = 1;
      count++;
    }
  }

  if (count == 0) error->all(FLERR, "Incorrect args for pair coefficients");
}

/* ----------------------------------------------------------------------
   init specific to this pair style
------------------------------------------------------------------------- */

void PairLSDEM::init_style()
{
  if (comm->ghost_velocity == 0)
    error->all(FLERR, "Pair ls/dem requires ghost atoms store velocity");

  if (!atom->xcom_flag || !atom->omega_flag || !atom->quat_flag  || !atom->grid_index_flag)
    error->all(FLERR, "Pair ls/dem requires atom style ls/dem");

  // An explicit "auto" keeps its historical meaning: it selects the
  // spacing-based cutoff even for decks containing a numeric pair_coeff cutoff.
  // With no style cutoff, each supplied coefficient cutoff takes precedence.
  const double spacing = auto_node_spacing();
  const double auto_cut = auto_cut_factor * spacing;
  if (cutoff_mode != FIXED_CUTOFF) maxcut = 0.0;
  bool used_auto = false;
  bool use_maxwell = false;
  double node_cutoff = 0.0;
  for (int i = 1; i <= atom->ntypes; i++) {
    for (int j = i; j <= atom->ntypes; j++) {
      if (!setflag[i][j]) continue;
      if (etan1[i][j] > 0.0 || etat1[i][j] > 0.0) use_maxwell = true;
      const double input = input_cut[i][j];
      if (cutoff_mode == AUTO_CUTOFF || input == AUTO_COEFF_CUTOFF) {
        if (spacing <= 0.0)
          error->all(FLERR, "Pair ls/dem found no grains to estimate node spacing; supply a cutoff");
        cut[i][j] = auto_cut;
        used_auto = true;
      } else if (input == INHERIT_CUTOFF) {
        if (cutoff_mode == COEFF_CUTOFF)
          error->all(FLERR, "Pair ls/dem requires a numeric cutoff or explicit auto for types {} {} "
                     "on pair_style or pair_coeff", i, j);
        cut[i][j] = maxcut;
      } else cut[i][j] = input;

      node_cutoff = MAX(node_cutoff, cut[i][j]);
      if (cutoff_mode != FIXED_CUTOFF) maxcut = MAX(maxcut, cut[i][j]);
      else if (cut[i][j] > maxcut)
        error->all(FLERR, "Maximum cutoff {} less than cutoff defined in pair coefficients {}",
                   maxcut, cut[i][j]);
    }
  }
  // Allocate both histories when any type pair uses a Maxwell arm.
  if ((use_maxwell || fix_maxwell) &&
      modify->get_fix_by_id(MAXWELL_FIX) != fix_maxwell)
    error->all(FLERR, "Fix ID {} is reserved for ls/dem Maxwell history", MAXWELL_FIX);
  if (use_maxwell && !fix_maxwell) {
    fix_maxwell = modify->add_fix(fmt::format(
        "{} all property/atom d_ls_dem_fn1 d2_ls_dem_fs1 3 writedata no", MAXWELL_FIX));
  } else if (!use_maxwell && fix_maxwell) {
    modify->delete_fix(MAXWELL_FIX);
    fix_maxwell = nullptr;
  }
  comm_forward = use_maxwell ? 11 : 7;

  if (used_auto && comm->me == 0)
    utils::logmesg(lmp, "pair ls/dem: auto node-node cutoff = {:.8g} ({:g} x largest node "
                   "spacing {:.8g})\n", auto_cut, auto_cut_factor, spacing);

  const double recommended = AUTO_CUT_FACTOR * spacing;
  if (!cutoff_warned && recommended > 0.0 && maxcut >= 2.0 * recommended) {
    cutoff_warned = true;
    if (comm->me == 0)
      error->warning(FLERR, "Pair ls/dem cutoff {:.8g} may be inefficient for this node spacing; "
                     "consider pair_style ls/dem auto or a cutoff near {:.8g}", maxcut, recommended);
  }

  // get fix data


  auto fixlist1 = modify->get_fix_by_style("rigid/ls/dem");
  auto fixlist2 = modify->get_fix_by_style("rigid/small/ls/dem");

  if (fixlist1.size() > 1)
    error->all(FLERR, "Must have no more than one instance of fix rigid/ls/dem");
  if (fixlist2.size() > 1)
    error->all(FLERR, "Must have no more than one instance of fix rigid/small/ls/dem");

  if (fixlist1.size() == 0 && fixlist2.size() == 0)
    error->all(FLERR, "Pair ls/dem requires at least one instance of fix rigid/ls/dem or rigid/small/ls/dem");


  int igroup_large, igroup_small, ws_large, ws_small;
  groupbit_large = -1;
  igroup_large = -1;
  ws_large = -1;
  if (fixlist1.size() == 1) {
    fix_rigid = dynamic_cast<FixRigidLSDEM *>(fixlist1.front());
    groupbit_large = fix_rigid->groupbit;
    igroup_large = fix_rigid->igroup;
    ws_large = fix_rigid->get_storage_model();
  }

  groupbit_small = -1;
  igroup_small = -1;
  ws_small = -1;
  if (fixlist2.size() == 1) {
    fix_rigid_small = dynamic_cast<FixRigidSmallLSDEM *>(fixlist2.front());
    groupbit_small = fix_rigid_small->groupbit;
    igroup_small = fix_rigid_small->igroup;
    ws_small = fix_rigid_small->get_storage_model();

    // the contact history stores the molecule ID of the touched grain as an int
    //   (i_ls_dem_touch_id) and the candidate lists pack it in 31 bits
    tagint maxmol = 0;
    tagint *molecule = atom->molecule;
    int *mask = atom->mask;
    for (int i = 0; i < atom->nlocal; i++)
      if (mask[i] & groupbit_small) maxmol = MAX(maxmol, molecule[i]);
    MPI_Allreduce(MPI_IN_PLACE, &maxmol, 1, MPI_LMP_TAGINT, MPI_MAX, world);
    if (maxmol > MAXSMALLINT)
      error->all(FLERR, "Pair ls/dem requires molecule IDs of fix rigid/small/ls/dem grains "
                 "up to {}, found {}", MAXSMALLINT, maxmol);
  }

  if (ws_large != -1 && ws_small != -1)
    if (ws_large != ws_small)
      error->all(FLERR, "Must use same storage option for rigid/ls/dem and rigid/small/ls/dem");
  watershed_flag = MAX(ws_large, ws_small);

  // array: a contact between a ghost node r and a local node c needs every node of c's grain
  //   closer to r than c, those are within 2 x cutoff of c, and atoms move up to half the skin
  //   between rebuilds, so the ghost cutoff must be 2 x cutoff + skin
  // watershed: bin ownership needs no other nodes, the neighbor cutoff is enough
  // compare with cutghostuser, neighbor->cutneighmax is not yet set by neighbor->init()

  if (!fixlist2.empty() && fixlist2.front()->comm_multi_flag && (comm->mode == Comm::SINGLE)) {
    const double mincut = (watershed_flag ? node_cutoff : 2.0 * node_cutoff) + neighbor->skin;
    const double warncut = mincut + node_cutoff;
    const double requested = comm->cutghostuser;
    const char *storage = watershed_flag ? "watershed" : "array";

    // Comm keeps the user setting and our automatic array cutoff in the same field.
    // Recalculate our own value when the node cutoff or skin changes between runs.
    if (requested == 0.0 || requested == auto_halo) {
      auto_halo = watershed_flag ? 0.0 : mincut;
      comm->cutghostuser = auto_halo;
    } else {
      auto_halo = 0.0;
      // Allow one unit of roundoff when comparing decimal input to a calculated limit.
      if (requested < std::nextafter(mincut, 0.0))
        error->all(FLERR, "Pair ls/dem {} storage with ghost/multi yes: regular communication "
                   "cutoff {} is too short and would miss interactions; recommended cutoff is {}",
                   storage, requested, mincut);
      if (!halo_warned && (std::nextafter(requested, 0.0) > warncut)) {
        halo_warned = true;
        if (comm->me == 0)
          error->warning(FLERR, "Pair ls/dem {} storage with ghost/multi yes: regular communication "
                         "cutoff {} may be inefficient; recommended cutoff is {} unless another "
                         "style needs more", storage, requested, mincut);
      }
    }
  } else if (!watershed_flag) {
    const double mincut = 2.0 * maxcut + neighbor->skin;
    if (comm->mode == Comm::SINGLE) {
      if (comm->cutghostuser < mincut) {
        if (comm->me == 0)
          error->warning(FLERR, "Increasing communication cutoff to {:.8g} for pair ls/dem with "
                         "array storage (2 x cutoff + skin)", mincut);
        comm->cutghostuser = mincut;
      }
    } else if (comm->me == 0) {
      error->warning(FLERR, "Pair ls/dem with array storage requires a communication cutoff of at "
                     "least {:.8g} (2 x cutoff + skin) for all atoms, it is not set automatically "
                     "with comm_modify mode multi", mincut);
    }
  }

  if (groupbit_small == -1 && igroup_large != 0)
    error->all(FLERR, "If only using fix rigid/ls/dem, it must use group all");

  if (groupbit_large == -1 && igroup_small != 0)
    error->all(FLERR, "If only using fix rigid/small/ls/dem, it must use group all");

  if (groupbit_small != -1 && groupbit_large != -1) {
    int missing_atoms = 0;
    int overlap_atoms = 0;
    int *mask = atom->mask;
    for (size_t i = 0; i < atom->nlocal; i++) {
      if ((mask[i] & groupbit_small) && (mask[i] & groupbit_large)) {
        overlap_atoms++;
      } else if (!(mask[i] & groupbit_small) && !(mask[i] & groupbit_large)) {
        missing_atoms++;
      }
    }

    int total_atoms;
    MPI_Allreduce(&missing_atoms, &total_atoms, 1, MPI_INT, MPI_SUM, world);
    if (total_atoms > 0)
      error->all(FLERR, "All atoms must be in group of either fix rigid/ls/dem or fix rigid/small/ls/dem");

    MPI_Allreduce(&overlap_atoms, &total_atoms, 1, MPI_INT, MPI_SUM, world);
    if (total_atoms > 0)
      error->all(FLERR, "No atoms may be in both groups fix rigid/ls/dem or fix rigid/small/ls/dem");
  }

  // a node at depth u inside a grain only has a contact while a node of that grain is within
  //   the cutoff, on a flat surface its nearest node is up to h = spacing / sqrt(2) to the side,
  //   so contacts are found while u < sqrt(cutoff^2 - h^2); deeper overlaps lose contacts and
  //   grains can pass through each other; the warning comes a quarter node spacing before that

  const double hside = spacing / MY_SQRT2;
  overlap_det = overlap_limit = 0.0;
  if ((spacing > 0.0) && (maxcut > hside)) {
    overlap_det = sqrt(maxcut * maxcut - hside * hside);
    overlap_limit = overlap_det - 0.25 * spacing;
  }
  maxoverlap = 0.0;
  overlap_warned = 0;

  // A molecule-based exclusion is meaningful only when molecule IDs define the grains.
  // Recommend the rigid fix's group so the user can decide whether other styles need these pairs.
  auto missing_exclusion = [&](int igroup) {
    int excluded_groups = 0;
    for (int i = 0; i < neighbor->nex_mol; ++i) {
      if (!neighbor->ex_mol_intra[i]) continue;
      const int excluded = neighbor->ex_mol_group[i];
      if (excluded == 0 || excluded == igroup) return false;
      excluded_groups |= group->bitmask[excluded];
    }
    if (!excluded_groups) return true;

    // A differently named exclusion group may cover the same atoms.
    int incomplete_groups = 0;
    for (int i = 0; i < atom->nlocal; ++i)
      if (atom->mask[i] & group->bitmask[igroup]) incomplete_groups |= ~atom->mask[i];
    MPI_Allreduce(MPI_IN_PLACE, &incomplete_groups, 1, MPI_INT, MPI_BOR, world);
    return (excluded_groups & ~incomplete_groups) == 0;
  };
  if (!exclusion_warned) {
    int missing = -1;
    if (igroup_large >= 0 && fix_rigid->grains_by_molecule() && missing_exclusion(igroup_large))
      missing = igroup_large;
    else if (igroup_small >= 0 && fix_rigid_small->grains_by_molecule() && missing_exclusion(igroup_small))
      missing = igroup_small;
    if (missing >= 0) {
      exclusion_warned = true;
      if (comm->me == 0)
        error->warning(FLERR, "Pair ls/dem neighbor lists may be inefficient without intramolecular "
                       "exclusion; consider neigh_modify exclude molecule/intra {} if other pair "
                       "styles do not need those pairs", group->names[missing]);
    }
  }
  neighbor->add_request(this, watershed_flag ? NeighConst::REQ_DEFAULT : NeighConst::REQ_GHOST);
}

/* ----------------------------------------------------------------------
   warn once per run if a contact is deeper than the pair cutoff can follow,
   checked on thermo output steps and the last step of a run
------------------------------------------------------------------------- */

void PairLSDEM::check_overlap()
{
  if (overlap_warned || (overlap_limit <= 0.0)) return;
  if ((update->ntimestep != output->next_thermo) && (update->ntimestep != update->laststep))
    return;

  double maxall = 0.0;
  MPI_Allreduce(&maxoverlap, &maxall, 1, MPI_DOUBLE, MPI_MAX, world);
  if (maxall <= overlap_limit) return;
  overlap_warned = 1;
  if (comm->me == 0)
    error->warning(FLERR,
                   "Pair ls/dem overlap {:.6g} by step {} is close to the deepest overlap {:.6g} "
                   "that the cutoff {:.6g} can follow, deeper overlaps lose contacts and grains "
                   "may pass through each other: use stiffer contacts, a smaller load or "
                   "timestep, or a larger cutoff",
                   maxall, update->ntimestep, overlap_det, maxcut);
}

/* ----------------------------------------------------------------------
   largest nearest-neighbor node spacing over all grains
   fix rigid/small/ls/dem grains use their molecule templates,
   fix rigid/ls/dem grains (no templates) gather their atoms, so the
   estimate does not depend on the number of MPI ranks
------------------------------------------------------------------------- */

double PairLSDEM::auto_node_spacing()
{
  double spacing = 0.0;
  std::vector<std::array<double, 3>> p;

  for (int im = 0; im < atom->nmolecule; im++) {
    Molecule *onemol = atom->molecules[im];
    if (!onemol->lsdemflag) continue;
    p.resize(onemol->natoms);
    for (int a = 0; a < onemol->natoms; a++)
      for (int d = 0; d < 3; d++) p[a][d] = onemol->x[a][d];
    spacing = MAX(spacing, max_nearest_node_gap(p));
  }

  auto fixlist = modify->get_fix_by_style("^rigid/ls/dem");
  if (fixlist.empty()) return spacing;
  if (!atom->molecule_flag)
    if (cutoff_mode != FIXED_CUTOFF)
      error->all(FLERR, "Pair ls/dem cutoff auto with fix rigid/ls/dem requires molecule IDs");
    else
      return 0.0;

  // gather the unwrapped coordinates and molecule IDs of all atoms in the fix group

  const int groupbit_fix = fixlist.front()->groupbit;
  const int nlocal = atom->nlocal;
  int *mask = atom->mask;
  tagint *molecule = atom->molecule;
  imageint *image = atom->image;
  double **x = atom->x;

  std::vector<double> sendbuf;
  double unwrap[3];
  for (int i = 0; i < nlocal; i++) {
    if (!(mask[i] & groupbit_fix)) continue;
    domain->unmap(x[i], image[i], unwrap);
    sendbuf.push_back((double) molecule[i]);
    sendbuf.insert(sendbuf.end(), unwrap, unwrap + 3);
  }

  const int nprocs = comm->nprocs;
  int nsend = sendbuf.size();
  std::vector<int> recvcounts(nprocs), displs(nprocs);
  MPI_Allgather(&nsend, 1, MPI_INT, recvcounts.data(), 1, MPI_INT, world);
  bigint ntotal = 0;
  for (int iproc = 0; iproc < nprocs; iproc++) {
    displs[iproc] = ntotal;
    ntotal += recvcounts[iproc];
  }
  if (ntotal > MAXSMALLINT)
    if (cutoff_mode != FIXED_CUTOFF)
      error->all(FLERR, "Too many atoms in fix rigid/ls/dem for pair ls/dem cutoff auto");
    else
      return -1;
  if (sendbuf.empty()) sendbuf.push_back(0.0);
  std::vector<double> recvbuf(MAX(ntotal, 1));
  MPI_Allgatherv(sendbuf.data(), nsend, MPI_DOUBLE, recvbuf.data(), recvcounts.data(),
                 displs.data(), MPI_DOUBLE, world);

  std::map<tagint, std::vector<std::array<double, 3>>> bodies;
  for (bigint m = 0; m < ntotal; m += 4)
    bodies[(tagint) recvbuf[m]].push_back({recvbuf[m + 1], recvbuf[m + 2], recvbuf[m + 3]});

  // share the per-body work across ranks, the maximum is the same on any number of ranks

  double spacing_local = 0.0, spacing_large = 0.0;
  int ibody = 0;
  for (auto &body : bodies) {
    if (ibody++ % nprocs != comm->me) continue;
    spacing_local = MAX(spacing_local, max_nearest_node_gap(body.second));
  }
  MPI_Allreduce(&spacing_local, &spacing_large, 1, MPI_DOUBLE, MPI_MAX, world);

  return MAX(spacing, spacing_large);
}

/* ---------------------------------------------------------------------- */

void PairLSDEM::setup()
{
  // the ghost atoms are recreated in each setup, so refill the body info at the next compute()
  binfo_lastbuild = -1;
  segs_lastbuild = -1;

  int tmp1, tmp2;
  index_ls_dem_n = atom->find_custom("ls_dem_n", tmp1, tmp2);
  index_ls_dem_fs = atom->find_custom("ls_dem_fs", tmp1, tmp2);
  index_ls_dem_touch_id = atom->find_custom("ls_dem_touch_id", tmp1, tmp2);
  index_ls_dem_fn1 = atom->find_custom("ls_dem_fn1", tmp1, tmp2);
  index_ls_dem_fs1 = atom->find_custom("ls_dem_fs1", tmp1, tmp2);
}

/* ----------------------------------------------------------------------
   Forward the atom's previous contact state to its copies in the ghost region.
------------------------------------------------------------------------- */

int PairLSDEM::pack_forward_comm(int n, int *list, double *buf, int, int *)
{
  double **normal = atom->darray[index_ls_dem_n], **shear = atom->darray[index_ls_dem_fs];
  int *touch = atom->ivector[index_ls_dem_touch_id];
  double *fn1 = fix_maxwell ? atom->dvector[index_ls_dem_fn1] : nullptr;
  double **fs1 = fix_maxwell ? atom->darray[index_ls_dem_fs1] : nullptr;
  int m = 0;
  for (int k = 0; k < n; ++k) {
    const int i = list[k];
    buf[m++] = touch[i];
    std::copy_n(normal[i], 3, buf + m);
    std::copy_n(shear[i], 3, buf + m + 3);
    m += 6;
    if (fix_maxwell) {
      buf[m++] = fn1[i];
      std::copy_n(fs1[i], 3, buf + m);
      m += 3;
    }
  }
  return m;
}

void PairLSDEM::unpack_forward_comm(int n, int first, double *buf)
{
  double **normal = atom->darray[index_ls_dem_n], **shear = atom->darray[index_ls_dem_fs];
  int *touch = atom->ivector[index_ls_dem_touch_id];
  double *fn1 = fix_maxwell ? atom->dvector[index_ls_dem_fn1] : nullptr;
  double **fs1 = fix_maxwell ? atom->darray[index_ls_dem_fs1] : nullptr;
  int m = 0;
  for (int i = first; i < first + n; ++i) {
    touch[i] = static_cast<int>(buf[m++]);
    std::copy_n(buf + m, 3, normal[i]);
    std::copy_n(buf + m + 3, 3, shear[i]);
    m += 6;
    if (fix_maxwell) {
      fn1[i] = buf[m++];
      std::copy_n(buf + m, 3, fs1[i]);
      m += 3;
    }
  }
}

/* ----------------------------------------------------------------------
   init for one type pair i,j and corresponding j,i
------------------------------------------------------------------------- */

double PairLSDEM::init_one(int i, int j)
{
  if (setflag[i][j] == 0) {
    cut[i][j] = mix_distance(cut[i][i], cut[j][j]);
    kn[i][j] = mix_energy(kn[i][i], kn[j][j], cut[i][i], cut[j][j]);
    kt[i][j] = mix_energy(kt[i][i], kt[j][j], cut[i][i], cut[j][j]);
    mu[i][j] = 0.5 * (mu[i][i] + mu[j][j]); // Arithmetic mean mixing rule
    etan[i][j] = mix_energy(etan[i][i], etan[j][j], cut[i][i], cut[j][j]);
    etat[i][j] = mix_energy(etat[i][i], etat[j][j], cut[i][i], cut[j][j]);
    knp[i][j] = mix_energy(knp[i][i], knp[j][j], cut[i][i], cut[j][j]);
    decayn1[i][j] = mix_energy(decayn1[i][i], decayn1[j][j], cut[i][i], cut[j][j]);
    etan1[i][j] = mix_energy(etan1[i][i], etan1[j][j], cut[i][i], cut[j][j]);
    decayt1[i][j] = mix_energy(decayt1[i][i], decayt1[j][j], cut[i][i], cut[j][j]);
    etat1[i][j] = mix_energy(etat1[i][i], etat1[j][j], cut[i][i], cut[j][j]);
  }

  // DvdH: For most contact models mixing will not be simple.
  // I would probably discourage the use of this, or give a warning.

  // Enforces symmetry
  cut[j][i] = cut[i][j];
  kn[j][i] = kn[i][j];
  kt[j][i] = kt[i][j];
  mu[j][i] = mu[i][j];
  knp[j][i] = knp[i][j];
  etan[j][i] = etan[i][j];
  etat[j][i] = etat[i][j];
  decayn1[j][i] = decayn1[i][j];
  etan1[j][i] = etan1[i][j];
  decayt1[j][i] = decayt1[i][j];
  etat1[j][i] = etat1[i][j];

  return cut[i][j];
}

/* ----------------------------------------------------------------------
   proc 0 writes to restart file
------------------------------------------------------------------------- */

void PairLSDEM::write_restart(FILE *fp)
{
  write_restart_settings(fp);

  int i, j;
  for (i = 1; i <= atom->ntypes; i++)
    for (j = i; j <= atom->ntypes; j++) {
      fwrite(&setflag[i][j], sizeof(int), 1, fp);
      if (setflag[i][j]) {
        fwrite(&kn[i][j], sizeof(double), 1, fp);
        fwrite(&kt[i][j], sizeof(double), 1, fp);
        fwrite(&mu[i][j], sizeof(double), 1, fp);
        fwrite(&etan[i][j], sizeof(double), 1, fp);
        fwrite(&etat[i][j], sizeof(double), 1, fp);
        fwrite(&knp[i][j], sizeof(double), 1, fp);
        fwrite(&input_cut[i][j], sizeof(double), 1, fp);
        fwrite(&decayn1[i][j], sizeof(double), 1, fp);
        fwrite(&etan1[i][j], sizeof(double), 1, fp);
        fwrite(&decayt1[i][j], sizeof(double), 1, fp);
        fwrite(&etat1[i][j], sizeof(double), 1, fp);
      }
    }
}

/* ----------------------------------------------------------------------
   proc 0 reads from restart file, bcasts
------------------------------------------------------------------------- */

void PairLSDEM::read_restart(FILE *fp)
{
  read_restart_settings(fp);
  allocate();

  int i, j;
  int me = comm->me;
  for (i = 1; i <= atom->ntypes; i++)
    for (j = i; j <= atom->ntypes; j++) {
      if (me == 0) utils::sfread(FLERR, &setflag[i][j], sizeof(int), 1, fp, nullptr, error);
      MPI_Bcast(&setflag[i][j], 1, MPI_INT, 0, world);
      if (setflag[i][j]) {
        if (me == 0) {
          utils::sfread(FLERR, &kn[i][j], sizeof(double), 1, fp, nullptr, error);
          utils::sfread(FLERR, &kt[i][j], sizeof(double), 1, fp, nullptr, error);
          utils::sfread(FLERR, &mu[i][j], sizeof(double), 1, fp, nullptr, error);
          utils::sfread(FLERR, &etan[i][j], sizeof(double), 1, fp, nullptr, error);
          utils::sfread(FLERR, &etat[i][j], sizeof(double), 1, fp, nullptr, error);
          utils::sfread(FLERR, &knp[i][j], sizeof(double), 1, fp, nullptr, error);
          utils::sfread(FLERR, &input_cut[i][j], sizeof(double), 1, fp, nullptr, error);
          utils::sfread(FLERR, &decayn1[i][j], sizeof(double), 1, fp, nullptr, error);
          utils::sfread(FLERR, &etan1[i][j], sizeof(double), 1, fp, nullptr, error);
          utils::sfread(FLERR, &decayt1[i][j], sizeof(double), 1, fp, nullptr, error);
          utils::sfread(FLERR, &etat1[i][j], sizeof(double), 1, fp, nullptr, error);
        }
        MPI_Bcast(&kn[i][j], 1, MPI_DOUBLE, 0, world);
        MPI_Bcast(&kt[i][j], 1, MPI_DOUBLE, 0, world);
        MPI_Bcast(&mu[i][j], 1, MPI_DOUBLE, 0, world);
        MPI_Bcast(&etan[i][j], 1, MPI_DOUBLE, 0, world);
        MPI_Bcast(&etat[i][j], 1, MPI_DOUBLE, 0, world);
        MPI_Bcast(&knp[i][j], 1, MPI_DOUBLE, 0, world);
        MPI_Bcast(&input_cut[i][j], 1, MPI_DOUBLE, 0, world);
        MPI_Bcast(&decayn1[i][j], 1, MPI_DOUBLE, 0, world);
        MPI_Bcast(&etan1[i][j], 1, MPI_DOUBLE, 0, world);
        MPI_Bcast(&decayt1[i][j], 1, MPI_DOUBLE, 0, world);
        MPI_Bcast(&etat1[i][j], 1, MPI_DOUBLE, 0, world);
      }
    }
}

/* ----------------------------------------------------------------------
   proc 0 writes settings to restart file
------------------------------------------------------------------------- */

void PairLSDEM::write_restart_settings(FILE *fp)
{
  fwrite(&maxcut, sizeof(double), 1, fp);
  fwrite(&cutoff_mode, sizeof(int), 1, fp);
  fwrite(&auto_cut_factor, sizeof(double), 1, fp);
  const int mode = contact_build_fast | (exact_order << 1);
  fwrite(&mode, sizeof(int), 1, fp);
}

/* ----------------------------------------------------------------------
   proc 0 reads settings from restart file, bcasts
------------------------------------------------------------------------- */

void PairLSDEM::read_restart_settings(FILE *fp)
{
  if (comm->me == 0) {
    utils::sfread(FLERR, &maxcut, sizeof(double), 1, fp, nullptr, error);
    utils::sfread(FLERR, &cutoff_mode, sizeof(int), 1, fp, nullptr, error);
    utils::sfread(FLERR, &auto_cut_factor, sizeof(double), 1, fp, nullptr, error);
    utils::sfread(FLERR, &contact_build_fast, sizeof(int), 1, fp, nullptr, error);
  }
  MPI_Bcast(&maxcut, 1, MPI_DOUBLE, 0, world);
  MPI_Bcast(&cutoff_mode, 1, MPI_INT, 0, world);
  MPI_Bcast(&auto_cut_factor, 1, MPI_DOUBLE, 0, world);
  MPI_Bcast(&contact_build_fast, 1, MPI_INT, 0, world);
  exact_order = (contact_build_fast >> 1) & 1;
  contact_build_fast &= 1;
}

/* ----------------------------------------------------------------------
   proc 0 writes to data file
------------------------------------------------------------------------- */

void PairLSDEM::write_data(FILE *fp)
{
  for (int i = 1; i <= atom->ntypes; i++)
    fprintf(fp, "%d %g %g %g %g %g %g %g %g %g %g %g\n", i, kn[i][i], kt[i][i], mu[i][i], etan[i][i], etat[i][i], knp[i][i], cut[i][i],
      decayn1[i][i], etan1[i][i], decayt1[i][i], etat1[i][i]);
}

/* ----------------------------------------------------------------------
   proc 0 writes all pairs to data file
------------------------------------------------------------------------- */

void PairLSDEM::write_data_all(FILE *fp)
{
  for (int i = 1; i <= atom->ntypes; i++)
    for (int j = i; j <= atom->ntypes; j++)
      fprintf(fp, "%d %d %g %g %g %g %g %g %g %g %g %g %g\n", i, j, kn[i][j], kt[i][j], mu[i][j], etan[i][j], etat[i][j], knp[i][j], cut[i][j],
        decayn1[i][j], etan1[i][j], decayt1[i][j], etat1[i][j]);
}
