.. index:: pair_style ls/dem
.. index:: pair_style ls/dem/kk

pair_style ls/dem command
=========================

Accelerator Variants: *ls/dem/kk*

Syntax
""""""

.. code-block:: LAMMPS

   pair_style ls/dem [cutoff | auto [factor]] [method fast|transparent] [order list|exact]
   pair_coeff I J kn kt mu etan etat knp [cutoff | auto] [kn1 etan1 [kt1 etat1]]

Description
"""""""""""

This style computes contact forces between rigid grains represented by surface
nodes and level sets. It requires the LSDEM and RIGID packages.

.. versionadded:: TBD

Supply a numeric cutoff or explicitly request ``auto`` on the pair style or
its coefficients. A numeric style cutoff is the maximum LS-DEM search
distance. Coefficients that omit a cutoff inherit that style setting.

``pair_style ls/dem auto`` selects twice the largest estimated surface-node
spacing for every type pair assigned to LS-DEM. Use ``auto 3`` to select
three times the spacing. In this mode numeric cutoffs on ``pair_coeff``
are placeholders retained for compatibility. With a bare ``pair_style ls/dem``,
specify a cutoff or ``auto`` on each assigned coefficient. The :doc:`neighbor`
command and the units determine the shared neighbor skin.

A cutoff at least twice the standard automatic recommendation triggers a
one-time efficiency warning with the estimated distance. A molecule-based
rigid fix can also trigger a one-time warning recommending
``neigh_modify exclude molecule/intra group-ID``. This optional exclusion
affects other neighbor lists using that group. Enable it only when those
interactions can be omitted for all styles.

The tangential Maxwell arm carries its traction vector with the rotating
contact plane. A change in slip direction can therefore leave a traction
component transverse to the new slip. When any type pair uses a Maxwell
arm, the pair style allocates both history fields. After the first run,
``d_ls_dem_fn1`` gives the normal Maxwell traction and ``d2_ls_dem_fs1[1]``
through ``[3]`` give the Cartesian components of the tangential Maxwell
traction on the history node. When the node separates from its tracked
grain, the contact reset also clears both Maxwell tractions.

In the default fast method, each query node keeps a separate list of nearby
surface nodes for each partner grain. A neighbor rebuild can discard the
whole list when that grain's level set cannot reach the query node before
the next rebuild and there is no shear history to clear. At each step the
remaining lists supply the closest candidate or the owner of the watershed
bin. The transparent method looks up contacts directly for comparison.

The KOKKOS variant implements the fast method. Use the CPU pair style
for a transparent reference calculation.

For molecule-defined grains with ``fix rigid/small/ls/dem``, the ghost
communication cutoff must cover the largest owner-to-node distance plus
the LS-DEM pair cutoff. Use :doc:`comm_modify cutoff <comm_modify>` when
the neighbor cutoff is shorter. For a small number of large grains,
``fix rigid/ls/dem`` stores body information on every rank and avoids
this owner-distance requirement at the cost of global reductions.

.. note::

   Without an infile, ``fix rigid/small/ls/dem`` takes the mass and level
   set of each grain from its molecule template and its velocity from the
   velocities of its nodes, divided by the number of nodes, so values given
   with the :doc:`velocity <velocity>` command are scaled down by that
   number. This only happens when the grains are first set up: after
   :doc:`read_restart <read_restart>` with the same fix ID and style, the
   nodes keep the velocities of their grains. Restart files do not store
   molecule templates, so define them again with the :doc:`molecule
   <molecule>` command after ``read_restart``, in the same order as in the
   original input. The node masses should add up to the mass of the
   template, otherwise the velocities after a restart are scaled by the
   ratio of the two masses.

With array storage, the closest node to a ghost query node must be chosen
among all nodes of the partner grain near it, which can lie up to twice the
pair cutoff from the local atoms. The pair style therefore raises the
communication cutoff to at least twice the pair cutoff plus the neighbor
skin and prints a warning when it does so. The neighbor lists keep the pair
cutoff plus skin. Watershed storage needs only the usual neighbor cutoff.
With ``comm_modify mode multi`` the cutoff is not adjusted automatically
and a warning gives the required value.

.. include:: accel_styles.rst
