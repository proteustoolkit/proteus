#!/bin/sh
# ymf spec -> generator inputs -> generated.h.  usage: sh regenerate.sh <ymf checkout>   (inside an env with sympy; PYTHONPATH gets <ymf>/src)
# The inputs are the sub-problems of the dam break (2D, and 3D for VOF, NCLS and MCorr: the 3D deck's run) and of the porous dam break (2D and 3D); the kernels listed are the ones
# the engine takes (the others, `flow`, are refused by the generator and tested as refusals).
set -e
cd "$(dirname "$0")"
YMF=${1:?path to a ymf checkout}
rm -f inputs/*.json
PYTHONPATH="$YMF/src:." python make_inputs.py "$YMF/tests/fixtures/two_phase"
python generate.py ../generated.h inputs/vof_2d.json inputs/ncls_2d.json inputs/rdls_2d.json inputs/mcorr_2d.json \
  inputs/porous_vof_2d.json inputs/porous_vof_3d.json inputs/porous_ncls_2d.json inputs/porous_ncls_3d.json \
  inputs/porous_mcorr_2d.json inputs/porous_mcorr_3d.json inputs/porous_rdls_3d.json \
  inputs/transport_2d.json inputs/transport_lagged_2d.json inputs/transport_step_2d.json \
  inputs/reacdiff_2d.json inputs/rdls_nosc_2d.json \
  inputs/flow_2d.json inputs/flow_nc_2d.json inputs/flow_proteus_2d.json inputs/flow_unlagged_2d.json inputs/flow_alias_2d.json \
  inputs/flow_sc_alias_2d.json inputs/flow_nc_3d.json inputs/flow_proteus_3d.json inputs/flow_unlagged_3d.json \
  inputs/flow_alias_3d.json inputs/flow_sc_alias_3d.json inputs/flow_nonsym_2d.json inputs/flow_incomplete_2d.json \
  inputs/vof_unlagged_2d.json inputs/ncls_unlagged_2d.json inputs/rdls_proteus_2d.json \
  inputs/vof_sglag_2d.json inputs/ncls_sglag_2d.json inputs/vof_unlagged_sglag_2d.json inputs/ncls_unlagged_sglag_2d.json inputs/rdls_proteus_sglag_2d.json \
  inputs/rdls_proteus_exact_2d.json inputs/rdls_proteus_exact_sglag_2d.json inputs/mcorr_theta_2d.json \
  inputs/vof_theta_2d.json inputs/vof_theta_unlagged_2d.json inputs/vof_theta_sglag_2d.json inputs/vof_theta_unlagged_sglag_2d.json \
  inputs/rdls_proteus_3d.json inputs/rdls_proteus_sglag_3d.json inputs/rdls_proteus_exact_3d.json inputs/rdls_proteus_exact_sglag_3d.json \
  inputs/vof_3d.json inputs/ncls_3d.json inputs/mcorr_3d.json inputs/vof_unlagged_3d.json inputs/ncls_unlagged_3d.json \
  inputs/mcorr_exact_2d.json inputs/mcorr_exact_3d.json inputs/mcorr_theta_exact_2d.json inputs/mcorr_theta_exact_3d.json \
  inputs/mcorr_theta_3d.json inputs/vof_theta_3d.json inputs/vof_theta_unlagged_3d.json \
  inputs/vof_theta_sglag_3d.json inputs/vof_theta_unlagged_sglag_3d.json \
  inputs/porous_flow_proteus_2d.json inputs/porous_flow_unlagged_2d.json inputs/porous_flow_alias_2d.json inputs/porous_flow_sc_alias_2d.json inputs/porous_flow_proteus_3d.json inputs/flow_proteus_gz_3d.json \
  inputs/flow_unlagged_gz_3d.json inputs/flow_alias_gz_3d.json inputs/flow_sc_alias_gz_3d.json \
  inputs/porous_flow_proteus_gz_3d.json inputs/porous_flow_unlagged_gz_3d.json inputs/porous_flow_alias_gz_3d.json inputs/porous_flow_sc_alias_gz_3d.json inputs/mcorr_theta_solid_2d.json inputs/mcorr_theta_solid_3d.json
