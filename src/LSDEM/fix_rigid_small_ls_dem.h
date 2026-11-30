/* -*- c++ -*- ----------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://www.lammps.org/, Sandia National Laboratories
   LAMMPS development team: developers@lammps.org

   Copyright (2003) Sandia Corporation.  Under the terms of Contract
   DE-AC04-94AL85000 with Sandia Corporation, the U.S. Government retains
   certain rights in this software.  This software is distributed under
   the GNU General Public License.

   See the README file in the top-level LAMMPS directory.
------------------------------------------------------------------------- */

#ifdef FIX_CLASS
// clang-format off
FixStyle(rigid/small/ls/dem,FixRigidSmallLSDEM);
// clang-format on
#else

#ifndef LMP_FIX_RIGID_SMALL_LS_DEM_H
#define LMP_FIX_RIGID_SMALL_LS_DEM_H

#include "fix_rigid_small.h"
#include "ls_dem_extra.h"

#include <map>
#include <unordered_map>
#include <vector>

namespace LAMMPS_NS {

// what pair ls/dem and fix rigid/ls/dem use of fix rigid/small/ls/dem and its accelerated variants

class FixRigidSmallLSDEMAccess {
 public:
  struct BodyLS {
    int ilocal;            // index of owning atom, duplicate from Body
    int file_id;           // grid file ID, also used when looking up a ghost node's watershed
    // These are only needed by local bodies
    double grid_radius;    // scaled bound, exchanged with the complete BodyLS record
    double grid_vol;       // volume of LS grid
    double node_area;      // area associated with each grid node

    // These are needed by local + ghost bodies
    int style;             // style of memory, GLOBAL or DISTRIBUTED
    int grid_index;        // index of body's global memory
    int grid_size[3];      // size of total grain grid
    double grid_min[3];    // minimum values of total grain grid
    double grid_scale;     // scale factor for grid values, only needed for GLOBAL
    double grid_stride;    // the LS grid stride, assumed equal in all direction
    double quatd2g[4];     // quaternion that rotates from diagonal to grid frame for each rigid body
    tagint tagmin;              // smallest tag of atom in the body
  };

  virtual ~FixRigidSmallLSDEMAccess() noexcept(false) {}
  virtual int get_maxmol() = 0;
  virtual BodyLS *get_bodyLS_array() = 0;
  virtual int *get_atom2body_array() = 0;
  virtual bool grains_by_molecule() const = 0;
  virtual int get_storage_model() = 0;
  virtual void get_grid_info(int, LSDEMExtra::GridInfo &) = 0;
};

// the LS-DEM part of fix rigid/small/ls/dem, on top of fix rigid/small (Base) or one of
//   its accelerated variants

template <class Base> class FixRigidSmallLSDEMT : public Base, public FixRigidSmallLSDEMAccess {
  friend class ComputeRigidLSDEMLocal;

 protected:
  using Body = typename Base::Body;

  // Base depends on the template argument. Bring its members into scope for the shared LS-DEM code.
  using Base::atom, Base::comm, Base::domain, Base::error, Base::force;
  using Base::lmp, Base::memory, Base::modify, Base::update, Base::world;

  using Base::atom2body, Base::body, Base::bodyown, Base::bodytag, Base::reset_atom2body;
  using Base::grow_body, Base::nbody, Base::nghost_body, Base::nlocal_body, Base::nmax_body;
  using Base::displace, Base::eflags, Base::extended, Base::xcmimage;
  using Base::itensor_custom, Base::mass_custom, Base::xcm_custom;
  using Base::grav_group_bit, Base::gvec, Base::id_gravity, Base::langflag;
  using Base::inpfile, Base::maxmol, Base::onemols, Base::reinitflag, Base::setupflag;
  using Base::commflag, Base::comm_multi_flag, Base::n_extra_attributes;

 public:
  using Base::comm_border, Base::comm_forward, Base::extra_extent, Base::maxexchange;
  using Base::groupbit, Base::id, Base::restart_file, Base::style;

  FixRigidSmallLSDEMT(class LAMMPS *, int, char **);
  ~FixRigidSmallLSDEMT() override;
  int setmask() override;
  void post_constructor() override;
  void init() override;
  void setup_pre_force(int) override;
  void initial_integrate(int) override;
  void pre_force(int) override;

  void grow_arrays(int) override;
  void copy_arrays(int, int, int) override;
  void set_arrays(int) override;
  void write_restart_file(const char *) override;
  void write_restart(FILE *) override;
  void restart(char *) override;
  void set_molecule(int, tagint, int, double *, double *, double *) override;

  int pack_border(int, int *, double *) override;
  int unpack_border(int, int, double *) override;
  int pack_exchange(int, double *) override;
  int unpack_exchange(int, double *) override;
  int pack_forward_comm(int, int *, double *, int, int *) override;
  void unpack_forward_comm(int, int, double *) override;
  int pack_reverse_comm(int, int, double *) override;
  void unpack_reverse_comm(int, int *, double *) override;

  void setup_pre_neighbor() override;
  void pre_neighbor() override;

  double memory_usage() override;


  int get_maxmol() override { return maxmol; }
  BodyLS *get_bodyLS_array() override { return bodyLS; }
  int *get_atom2body_array() override { return atom2body; }
  int get_storage_model() override { return storage_mode; }
  bool grains_by_molecule() const override { return this->customflag == 0; }

  double get_ls_value(int, int, int, double*, double*);
  int get_bin(int, int, double*);
  int check_watershed_bin(int, int);
  void get_grid_info(int, LSDEMExtra::GridInfo &) override;

 protected:
  enum { PARENT, FULL_BODY_LS, INITIAL_LS, PROCESS_GS, PREFORCE_LS, SUBGRID_LS, WATERSHED_LS };

  int ls_read_flag, global_flag, distributed_flag, storage_mode;
  int read_quat;
  int restart_vel_flag;    // 1 if body velocities come from a previous run (restart file)
  int commflag_ls;
  int commflag_rev_ls;
  int nmax_distributed;
  int ws_chunk, ws_chunk_size;    // chunk of watershed bins pushed to ghosts in setup
  char *id_fix, *id_fix2;
  int index_ls_dem_touch_id;
  int duplicate_data;
  double **quat_custom;

  double maxcut, warncut;
  int dim, rcell;
  int subgrid_size[3];     // number of distributed subgrid points in each dimension

  BodyLS *bodyLS;          // list of rigid bodies, owned and ghost
  int nlocal_bodyLS;       // # of owned rigid bodies
  int nghost_bodyLS;       // # of ghost rigid bodies
  int nmax_bodyLS;         // max # of bodies that body can hold
  int bodysizeLS;          // sizeof(BodyLS) in doubles

  // per-atom quantities

  int *bodyownLS;           // mirror of bodyown
  int *node_index;          // node index in grain used in watershedding
  int *atom_grid_style;     // copy of LSData style for communication (hard to access BodyLS)

  // variables for global quantities

  int max_grid_size_flat;
  int n_global_grids;
  int index_grid_values;
  int index_grid_min;

  double **global_grids;
  std::vector<int> global_grid_size_flat;    // flattened size of each global grid

  // storage for global watershed

  std::vector<std::vector <std::unordered_map<int, double>>> global_ws_tables;
  std::vector<std::vector <std::unordered_map<int, double>>> global_ws_buffers;

  // storage for distributed watershed

  std::vector<std::unordered_map<int, double>> dist_ws_tables;
  std::vector<std::unordered_map<int, double>> dist_ws_buffers;

  // distributed watershed bins of all atoms in a fixed order while they are pushed to ghosts
  //   in setup, a relayed ghost resends chunks of its maps whose order changes as bins arrive

  std::vector<std::vector<std::pair<int, double>>> ws_flat;
  std::vector<std::size_t> ws_ntable;

  // LS grid file data

  struct LSData {
    int id;                     // integer ID for the grid
    int grid_index;             // index of grid in global storage
    int style;                  // memory style
    double stride;              // stride used in LS
    double grid_min[3];         // minimum LS grid point
    int grid_size[3];           // size of LS grid
    std::vector<tagint> bodies; // bodies using this data in the infile
    std::vector<double> scales; // scales for each body in the infile
  };

  std::map<std::string, LSData> gridfile_data;
  std::map<int, std::string> id_to_gridfile;
  std::map<std::string, int> gridfile_to_id;

  // local methods

  void process_levelsets();
  void duplicate_global_grids(int *);
  int pack_watershed(int, int *, double *);
  int unpack_watershed(int, int, double *);
  int pack_watershed_chunk(int, int *, double *);
  void unpack_watershed_chunk(int, int, double *);
  void calculate_xcom();
  void copy_mol_data_to_bodies();
  void copy_in_data_to_bodies();
  void compute_forces_and_torques() override;
  void set_grid_geometry(int, int *, double *);
  void compute_grain_properties(int, int *, double *, double, double *);
  void read_infile(int);
  void set_atom_grain_data();
  void read_gridfile(int, std::string, double *);
  void grow_body_ls();
  void reset_atom2body_ghost();
  double get_ls_value_array(int, int, double*);
  double get_ls_value_watershed(int, int, int, double*, double*);
};

class FixRigidSmallLSDEM final : public FixRigidSmallLSDEMT<FixRigidSmall> {
 public:
  FixRigidSmallLSDEM(class LAMMPS *lmp, int narg, char **arg) :
      FixRigidSmallLSDEMT<FixRigidSmall>(lmp, narg, arg)
  {
  }
};

}    // namespace LAMMPS_NS

#endif
#endif
