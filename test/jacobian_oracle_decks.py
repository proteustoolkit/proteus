"""The decks the Jacobian oracle runs (test_jacobian_oracle.py, jacobian_oracle_table.py): name -> environment of jacobian_oracle_mpi.py
(= step_retry_mpi.py's). Each is a few steps of a small deck; the models it carries are all checked."""

_RB = dict(DIR="surface_tension/rising_bubble_rans3p", SO="risingBubble_so.py", OPTS="nd=2 USE_SUPG_NS=1 ARTIFICIAL_VISCOSITY_NS=1",
           ATOL=1e-10, MAXITS=200, FT=0.004)

DECKS = {
    "damBreak": dict(DECK="damBreakLevelSet.py", OPTS="he=0.1 interface=0", FT=0.02),
    "damBreak-turbulence": dict(DECK="damBreakLevelSet.py", OPTS="he=0.1 turbulence=1", FT=0.02),
    "damBreak-clsvof": dict(DECK="damBreakLevelSet.py", OPTS="he=0.1 interface=1", FT=0.02),
    "fillingTank": dict(DECK="fillingTank.py", ATOL=1e-9, FT=0.02),
    "rising_bubble": dict(_RB),
    "beam_channel": dict(DIR="rans2p_ib", SO="beam_channel_p.py beam_channel_n.py", OPTS="beamRigid=False", FT=0.02),
    "bed_sediment": dict(DIR="RANS3PSed/bed_sediment", SO="tank_so.py", STEPEXACT=1, OPTS="duration=0.03 dtout=0.01 refinement=10"),
    "fsi": dict(DIR="FSI", DECK="floatingCylinder.py", OPTS="", FT=0.03),
    # 3D: RANS2P (3D kernel), VOF, NCLS, RDLS, MCorr on tetrahedra (directional check, the models are large)
    # RANS3PF 3D kernel (RANS3PF.h): CLSVOF + the projection scheme, directional check
    "marin3d": dict(DECK="marin.py", OPTS="he=0.5", FT=0.02),
    "damBreak3d": dict(DECK="damBreakLevelSet3D.py", OPTS="he=0.4", FT=0.02),
    "damBreak3d-noslip": dict(DECK="damBreakLevelSet3D.py", OPTS="he=0.4 noSlip=True", FT=0.02),
    "cylinder_ibm3d": dict(DIR="cylinder2D/ibm_rans2p_3D", SO="cylinder_so.py", OPTS="T=0.02 onlySaveFinalSolution=True"),
    "cylinder_sbm": dict(DIR="cylinder2D/sbm_method", SO="cylinder_so.py", STEPEXACT=1, OPTS="T=0.03 onlySaveFinalSolution=False", JAC_SIBLING="cylinder2D/ibm_method"),
    # RANS2P's cut-cell branches: the sharp interface (useExact) of the immersed-boundary cylinder (test_rans2p_cut_cells.py)
    "cylinder_cutcell": dict(DIR="cylinder2D/ibm_rans2p", SO="cylinder_so.py", OPTS="T=0.02 onlySaveFinalSolution=True", JAC_USEEXACT=1, JAC_SIBLING="cylinder2D/ibm_method",
                             JAC_BALL_RADIUS=0.12),
    "movemesh_monitor": dict(DIR="MoveMeshMonitor", SO="movemesh_monitor_steps_so.py -O petsc.options.asm", OPTS="", STEPEXACT=1, STOPAT=0.004),
    "levee": dict(DIR="salinity/levee_small", SO="ls_CCS_so.py", STOPAT=20.0),
    "levee-ev": dict(DIR="salinity/levee_small", SO="ls_CCS_ev_so.py", LEVEE_STAB=5, STOPAT=20.0),
    "tadr-supg": dict(DIR="TADR", SO="thelper_tadr_p.py thelper_tadr_n.py", OPTS="STABILIZATION_TYPE=0 FCT=False"),
    # the rotating disk has Dirichlet faces (the periodic 1D problem has none)
    "tadr-supg-2d": dict(DIR="TADR", SO="thelper_tadr_p.py thelper_tadr_n.py", OPTS="STABILIZATION_TYPE=0 FCT=False problem=1 unstructured=True refinement=0"),
    "m_comp_co2-hydrostatic": dict(DIR="m_comp_co2", SO="m_comp_co2_p.py m_comp_co2_n.py", OPTS="case='hydrostatic'"),
    "m_comp_co2-open_top": dict(DIR="m_comp_co2", SO="m_comp_co2_p.py m_comp_co2_n.py", OPTS="case='open_top'"),
    "richards-1d": dict(DIR="richards", SO="re_vgm_sand_10m_1d_p.py re_vgm_sand_10m_1d_c0p1_n.py"),
    "richards-2d": dict(DIR="richards", SO="re_vgm_sand_10x10m_2d_p.py re_vgm_sand_10x10m_2d_c0p1_n.py"),
}
