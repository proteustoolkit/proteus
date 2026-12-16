"""The decks the Jacobian oracle runs (test_jacobian_oracle.py, jacobian_oracle_table.py): name -> environment of jacobian_oracle_mpi.py
(= step_retry_mpi.py's). Each is a few steps of a small deck; the models it carries are all checked."""

_RB = dict(DIR="surface_tension/rising_bubble_rans3p", SO="risingBubble_so.py", OPTS="nd=2 USE_SUPG_NS=1 ARTIFICIAL_VISCOSITY_NS=1",
           ATOL=1e-10, MAXITS=200, FT=0.004)

DECKS = {
    "damBreak": dict(DECK="damBreakLevelSet.py", OPTS="he=0.1 interface=0", FT=0.02),
    "damBreak-turbulence": dict(DECK="damBreakLevelSet.py", OPTS="he=0.1 turbulence=1", FT=0.02),
    "damBreak-clsvof": dict(DECK="damBreakLevelSet.py", OPTS="he=0.1 interface=1", FT=0.02),
    "fillingTank": dict(DECK="fillingTank.py", ATOL=1e-9, FT=0.02),
    # C0 round 29: the full column-by-column check of RANS3PF on fillingTank (7.9k dofs, over the dense limit JAC_MAXDOF = 3000 of the default
    # directional check): ~28 min on one core on ceds-model, so it is listed here and run on request (jacobian_oracle_table.py fillingTank-dense),
    # not by the pytest decks. Measured: RANS3PF whole matrix 3.0e-11, worst block 6.6e-8 (the directional check: 1.4e-7), CLSVOF 9.0e-10,
    # PresInc 5.5e-11, Pres 2.9e-10, Transport 4.0e-11.
    "fillingTank-dense": dict(DECK="fillingTank.py", ATOL=1e-9, FT=0.02, JAC_MAXDOF=100000),
    "rising_bubble": dict(_RB),
    "beam_channel": dict(DIR="rans2p_ib", SO="beam_channel_p.py beam_channel_n.py", OPTS="beamRigid=False", FT=0.02),
    "bed_sediment": dict(DIR="RANS3PSed/bed_sediment", SO="tank_so.py", STEPEXACT=1, OPTS="duration=0.03 dtout=0.01 refinement=10"),
    "fsi": dict(DIR="FSI", DECK="floatingCylinder.py", OPTS="", FT=0.03),
    # 3D: RANS2P (3D kernel), VOF, NCLS, RDLS, MCorr on tetrahedra (directional check, the models are large)
    # RANS3PF 3D kernel (RANS3PF.h): CLSVOF + the projection scheme, directional check
    "marin3d": dict(DECK="marin.py", OPTS="he=0.5", FT=0.02),
    "damBreak3d": dict(DECK="damBreakLevelSet3D.py", OPTS="he=0.4", FT=0.02),
    "damBreak3d-noslip": dict(DECK="damBreakLevelSet3D.py", OPTS="he=0.4 noSlip=True", FT=0.02),
    # JAC_PERTURB: the exterior faces' upwind switch (RANS2P.h `flowSpeedNormal >= 0.0`, 1625 ff.) is a kink in the residual; the Jacobian takes one side.
    # With 1e-2 on this mesh (18288 dofs) some 1e5 face points make a handful lie within the finite-difference step of zero normal flow
    # (error 1.3e-2, and it falls linearly with the step: 0.13, 2e-2, 5e-4 at 1e-4, 1e-6, 1e-8); another base state, 3e-2: 2.0e-7, 1e-1: 5.0e-7
    "cylinder_ibm3d": dict(DIR="cylinder2D/ibm_rans2p_3D", SO="cylinder_so.py", OPTS="T=0.02 onlySaveFinalSolution=True", JAC_PERTURB=3e-2),
    "cylinder_sbm": dict(DIR="cylinder2D/sbm_method", SO="cylinder_so.py", STEPEXACT=1, OPTS="T=0.03 onlySaveFinalSolution=False", JAC_SIBLING="cylinder2D/ibm_method"),
    # RANS2P's cut-cell branches: the sharp interface (useExact) of the immersed-boundary cylinder (test_rans2p_cut_cells.py)
    "cylinder_cutcell": dict(DIR="cylinder2D/ibm_rans2p", SO="cylinder_so.py", OPTS="T=0.02 onlySaveFinalSolution=True", JAC_USEEXACT=1, JAC_SIBLING="cylinder2D/ibm_method",
                             JAC_BALL_RADIUS=0.12),
    # useExact set after the model was built: the guard refuses it (a 'skipped' record), noguard is what it prevents
    "cylinder_cutcell_late": dict(DIR="cylinder2D/ibm_rans2p", SO="cylinder_so.py", OPTS="T=0.02 onlySaveFinalSolution=True", JAC_USEEXACT_LATE=1, JAC_SIBLING="cylinder2D/ibm_method",
                                  JAC_BALL_RADIUS=0.12),
    "cylinder_cutcell_late_noguard": dict(DIR="cylinder2D/ibm_rans2p", SO="cylinder_so.py", OPTS="T=0.02 onlySaveFinalSolution=True", JAC_USEEXACT_LATE="noguard",
                                          JAC_SIBLING="cylinder2D/ibm_method", JAC_BALL_RADIUS=0.12),
    # VOF's cut cells (useExact_s): the damBreakLevelSet deck (RANS2P, VOF, NCLS, RDLS, MCorr) with a ball of RANS2P cut by the interface
    # (its corner at (1.2, 0.6)): from construction on, and set after the models were built (refused; noguard is what the refusal prevents)
    "vof_cutcell": dict(DECK="damBreakLevelSet.py", OPTS="he=0.1 interface=0", FT=0.02, JAC_USEEXACT=1, JAC_VOF_CUT=1,
                        JAC_BALL_CENTER="1.1,0.55,0.0", JAC_BALL_RADIUS=0.25),
    "vof_cutcell_late": dict(DECK="damBreakLevelSet.py", OPTS="he=0.1 interface=0", FT=0.02, JAC_USEEXACT=1, JAC_VOF_CUT="late",
                             JAC_BALL_CENTER="1.1,0.55,0.0", JAC_BALL_RADIUS=0.25),
    "vof_cutcell_late_noguard": dict(DECK="damBreakLevelSet.py", OPTS="he=0.1 interface=0", FT=0.02, JAC_USEEXACT=1, JAC_VOF_CUT="noguard",
                                     JAC_BALL_CENTER="1.1,0.55,0.0", JAC_BALL_RADIUS=0.25),
    "movemesh_monitor": dict(DIR="MoveMeshMonitor", SO="movemesh_monitor_steps_so.py -O petsc.options.asm", OPTS="", STEPEXACT=1, STOPAT=0.004),
    "levee": dict(DIR="salinity/levee_small", SO="ls_CCS_so.py", STOPAT=20.0),
    "levee-ev": dict(DIR="salinity/levee_small", SO="ls_CCS_ev_so.py", LEVEE_STAB=5, STOPAT=20.0),
    "tadr-supg": dict(DIR="TADR", SO="thelper_tadr_p.py thelper_tadr_n.py", OPTS="STABILIZATION_TYPE=0 FCT=False"),
    # the rotating disk has Dirichlet faces (the periodic 1D problem has none)
    "tadr-supg-2d": dict(DIR="TADR", SO="thelper_tadr_p.py thelper_tadr_n.py", OPTS="STABILIZATION_TYPE=0 FCT=False problem=1 unstructured=True refinement=0"),
    "m_comp_co2-hydrostatic": dict(DIR="m_comp_co2", SO="m_comp_co2_p.py m_comp_co2_n.py", OPTS="case='hydrostatic'"),
    "m_comp_co2-open_top": dict(DIR="m_comp_co2", SO="m_comp_co2_p.py m_comp_co2_n.py", OPTS="case='open_top'"),
    # ADR (the kernel of test/ci/ladr_sgs_2d: variable diffusion, subgrid error), C0 round 24
    "adr_sgs": dict(DIR="ci", SO="ladr_sgs_2d_p.py ladr_sgs_2d_n.py", OPTS="refinement=0"),
    # ADR's cut cells (the immersed interface of test/ci/ladr_ss_2d, test 13): from construction on, and read as set after the model was built
    # (the guard refuses it: a 'skipped' record; noguard is what it prevents), C0 round 25
    "adr_immersed": dict(DIR="ci", SO="ladr_ss_2d_p.py ladr_ss_2d_c0p1_n.py", OPTS="refinement=2 test=13.0 immersedSCIFEM_switch=1.0 immersedSCIFEM_penalty=1.0"),
    "adr_immersed_late": dict(DIR="ci", SO="ladr_ss_2d_p.py ladr_ss_2d_c0p1_n.py", OPTS="refinement=2 test=13.0 immersedSCIFEM_switch=1.0 immersedSCIFEM_penalty=1.0", JAC_CUT_LATE=1),
    "adr_immersed_late_noguard": dict(DIR="ci", SO="ladr_ss_2d_p.py ladr_ss_2d_c0p1_n.py", OPTS="refinement=2 test=13.0 immersedSCIFEM_switch=1.0 immersedSCIFEM_penalty=1.0", JAC_CUT_LATE="noguard"),
    # the embedded solid (Gamma_s: Nitsche + ghost penalty across the faces of cut cells), 3D plane
    "adr_embedded": dict(DIR="ci", SO="ladr_ss_3d_p.py ladr_ss_3d_n.py", OPTS="cut='plane' refinement=1"),
    "adr_embedded_late": dict(DIR="ci", SO="ladr_ss_3d_p.py ladr_ss_3d_n.py", OPTS="cut='plane' refinement=1", JAC_CUT_LATE=1),
    "adr_embedded_late_noguard": dict(DIR="ci", SO="ladr_ss_3d_p.py ladr_ss_3d_n.py", OPTS="cut='plane' refinement=1", JAC_CUT_LATE="noguard"),
    # ElastoPlastic (3D, one-element-thick slab, von Mises past yield with load stepping), a script and not a parun deck
    "elastoplastic": dict(JAC_SCRIPT="jacobian_oracle_solid_case.py"),
    "elastoplastic-mcdp": dict(JAC_SCRIPT="jacobian_oracle_solid_case.py", JAC_SOLID_MODEL="mcdp", JAC_SOLID_PHI=20, JAC_SOLID_PSI=10),
    "elastoplastic-tresca": dict(JAC_SCRIPT="jacobian_oracle_solid_case.py", JAC_SOLID_MODEL="tresca"),
    "elastoplastic-drucker_prager": dict(JAC_SCRIPT="jacobian_oracle_solid_case.py", JAC_SOLID_MODEL="drucker_prager", JAC_SOLID_PHI=20, JAC_SOLID_PSI=10),
    "elastoplastic-mohr_coulomb": dict(JAC_SCRIPT="jacobian_oracle_solid_case.py", JAC_SOLID_MODEL="mohr_coulomb", JAC_SOLID_PHI=20, JAC_SOLID_PSI=10),
    "richards-1d": dict(DIR="richards", SO="re_vgm_sand_10m_1d_p.py re_vgm_sand_10m_1d_c0p1_n.py"),
    "richards-2d": dict(DIR="richards", SO="re_vgm_sand_10x10m_2d_p.py re_vgm_sand_10x10m_2d_c0p1_n.py"),
}
