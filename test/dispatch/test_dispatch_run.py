"""C5 step 2: a split discretization runs from its dispatch through ymf_run, and the run is the deck's, bitwise.

Each case two ways, each in a directory of its own:

* the deck through parun: ``parun --TwoPhaseFlow damBreakLevelSet.py -C "final_time=0.03 dt_output=0.01 he=0.08
  genMesh=True"``, ``parun --SWEs dam3Bumps.py -C "final_time=0.5 dt_output=0.1 structured=False he=2.0 dam_x_location=16.05"``;
* the spec through ``pro run``: proteus.Dispatch maps level_set_five onto RANS2P, VOF, NCLS, RDLS and MCorr, and
  convex_limited onto SW2DCV, and proteus.DispatchRun builds the TwoPhaseFlowProblem or SWFlowProblem from that and
  from ymf's split plain data.

Every numeric array the two archives hold (every model's unknowns at every output time, the mesh, the material
types) must be bitwise equal, on one rank and on two (the partition pinned by ``-mat_partitioning_type current``).
The mesh records may differ only in the name of their HDF5 file.

dambreak_short.ymf writes the deck's phi_init with hypot, which ymf's notation has since cekees/ymf#12; with an
older ymf the dam-break case fails to parse, and should: it cannot match the deck without it.
"""
import os
import shutil
import subprocess
import sys

import pytest

pytest.importorskip("ymf.symbolic.split")
h5py = pytest.importorskip("h5py")
numpy = pytest.importorskip("numpy")

HERE = os.path.dirname(os.path.abspath(__file__))
DECKS = os.path.join(os.path.dirname(HERE), "TwoPhaseFlow")


def _mpiexec():
    beside = os.path.join(os.path.dirname(sys.executable), "mpiexec")
    return beside if os.path.exists(beside) else shutil.which("mpiexec")


MPIEXEC = _mpiexec()


def _run(command, cwd, ranks):
    env = dict(os.environ, OMP_NUM_THREADS="1", PETSC_OPTIONS="-mat_partitioning_type current")
    env.setdefault("FI_PROVIDER", "tcp")
    env.setdefault("OMPI_MCA_rmaps_base_oversubscribe", "1")
    env.setdefault("PRTE_MCA_rmaps_default_mapping_policy", ":oversubscribe")
    if ranks > 1:
        command = [MPIEXEC, "-n", str(ranks)] + command
    ran = subprocess.run(command, cwd=str(cwd), capture_output=True, text=True, timeout=600, env=env)
    return ran


def _arrays(path, stem):
    """{dataset: array} of an archive; a mesh record (text) with its file's name replaced by a placeholder."""
    out = {}
    with h5py.File(str(path), "r") as f:
        def visit(key, item):
            if not isinstance(item, h5py.Dataset):
                return
            value = item[()]
            if isinstance(value, numpy.ndarray) and value.dtype.kind in "SOU":
                value = numpy.array([v.replace(stem.encode() + b".h5", b"<archive>.h5") for v in value])
            elif isinstance(value, bytes):
                value = value.replace(stem.encode() + b".h5", b"<archive>.h5")
            out[key] = value
        f.visititems(visit)
    return out


def _parun():
    found = shutil.which("parun", path=os.path.dirname(sys.executable) + os.pathsep + os.environ.get("PATH", ""))
    return [found] if found else [sys.executable, os.path.join(os.path.dirname(os.path.dirname(HERE)), "scripts",
                                                               "parun")]


#: (deck directory, deck, parun's flag, its options, spec, what ymf_run says it dispatched to, a field that moves)
CASES = {
    "damBreakLevelSet": ("TwoPhaseFlow", "damBreakLevelSet.py", "--TwoPhaseFlow",
                         "final_time=0.03 dt_output=0.01 he=0.08 genMesh=True", "dambreak_short.ymf",
                         "level_set_five -- split, dispatched to flow RANS2P, vof VOF, ncls NCLS, rdls RDLS, "
                         "mcorr MCorr", "velocity_t4"),
    # the deck's eb_penalty_constant 1e6 as the weak velocity condition's `penalty` (no proteus: hint): C5 part 7
    "damBreakLevelSet_weak_penalty": ("TwoPhaseFlow", "damBreakLevelSet.py", "--TwoPhaseFlow",
                                      "final_time=0.03 dt_output=0.01 he=0.08 genMesh=True", "dambreak_short_weak.ymf",
                                      "level_set_five -- split, dispatched to flow RANS2P, vof VOF, ncls NCLS, rdls "
                                      "RDLS, mcorr MCorr", "velocity_t4"),
    "damBreak_projection_weak_penalty": ("TwoPhaseFlow", "damBreak.py", "--TwoPhaseFlow",
                                         "final_time=0.03 dt_output=0.01 he=0.08 genMesh=True",
                                         "dambreak_short_projection_weak.ymf",
                                         "clsvof_projection -- split, dispatched to clsvof CLSVOF, flow RANS3PF, "
                                         "pressureInc PresInc, pressure Pres, pressureInit PresInit", "velocity_t4"),
    # the same deck with interface=1: RANS2P and CLSVOF. The spec's atmosphere (p = 0, no flux, φ signed + where flow
    # enters) is setAtmosphere, which sets no CLSVOF data; the deck has the same boundary
    "damBreakLevelSet_clsvof": ("TwoPhaseFlow", "damBreakLevelSet.py", "--TwoPhaseFlow",
                                "final_time=0.03 dt_output=0.01 he=0.08 genMesh=True interface=1",
                                "dambreak_short_clsvof.ymf",
                                "level_set_clsvof -- split, dispatched to flow RANS2P, clsvof CLSVOF", "velocity_t4"),
    # the projection scheme: CLSVOF, RANS3PF, PresInc, Pres, PresInit (damBreak.py), the spec's atmosphere again
    # setAtmosphere. The deck's initial level set is its characteristic function (disc_ICs), the spec's a distance
    "damBreak_projection": ("TwoPhaseFlow", "damBreak.py", "--TwoPhaseFlow",
                            "final_time=0.03 dt_output=0.01 he=0.08 genMesh=True", "dambreak_short_projection.ymf",
                            "clsvof_projection -- split, dispatched to clsvof CLSVOF, flow RANS3PF, pressureInc "
                            "PresInc, pressure Pres, pressureInit PresInit", "velocity_t4"),
    # the same dam break on the stored mesh of test/TwoPhaseFlow (meshDambreak: the mesh of he=0.08) read as the deck reads it
    # with genMesh=False; a mesh that is already made has no h, the run measures its longest edge (STORED_HE) and
    # the deck is given the same he
    "damBreakLevelSet_stored": ("TwoPhaseFlow", "damBreakLevelSet.py", "--TwoPhaseFlow",
                                "final_time=0.03 dt_output=0.01 he={he} genMesh=False", "dambreak_short_stored.ymf",
                                "level_set_five -- split, dispatched to flow RANS2P, vof VOF, ncls NCLS, rdls RDLS, "
                                "mcorr MCorr", "velocity_t4"),
    # the gauges damBreak.py attaches (level-set height along lines on CLSVOF, pressure at points on Pres), as `gauges:`
    "damBreak_projection_gauges": ("TwoPhaseFlow", "damBreak.py", "--TwoPhaseFlow",
                                   "final_time=0.03 dt_output=0.01 he=0.08 genMesh=True",
                                   "dambreak_short_projection_gauges.ymf",
                                   "clsvof_projection -- split, dispatched to clsvof CLSVOF, flow RANS3PF, pressureInc "
                                   "PresInc, pressure Pres, pressureInit PresInit", "velocity_t4"),
    # the 3-D tank: Tank3D, TetGen at h = 0.4 (volume h^3/6), gravity along -z, the top open; the deck's iterative defaults
    "damBreakLevelSet3D": ("TwoPhaseFlow", "damBreakLevelSet3D.py", "--TwoPhaseFlow",
                           "final_time=0.03 dt_output=0.01 he=0.4", "dambreak3d_short.ymf",
                           "level_set_five -- split, dispatched to flow RANS2P, vof VOF, ncls NCLS, rdls RDLS, "
                           "mcorr MCorr", "velocity_t4"),
    # the dispersive model (sw_model 1, GN_SW2DCV: h, hu, hv and the auxiliaries h eta, h w, h beta) on the same basin
    "circular_dam_dispersive": ("SWFlow", "circular_damBreak.py", "--SWEs",
                                "sw_model=1 final_time=2.0 dt_output=0.4", "circular_dam_dispersive_short.ymf",
                                "relaxed_convex_limited -- split, dispatched to gn GN_SW2DCV", "h_u_t6"),
    # structured meshes with a cell count per axis: the deck's refinement 4 is nnx = 81, nny = 41 nodes (80 x 40 cells)
    "dam3Bumps_structured": ("SWFlow", "dam3Bumps.py", "--SWEs",
                             "final_time=0.5 dt_output=0.1 structured=True dam_x_location=16.05",
                             "dam3bumps_structured.ymf", "convex_limited -- split, dispatched to swe SW2DCV",
                             "h_u_t6"),
    # the dam3Bumps spec on the mesh of the deck's own run (dam3bumps.node, .ele ... in the deck's directory): read with
    # genMesh off, it must give the run of the mesh it was made by
    "dam3Bumps_stored": ("SWFlow", "dam3Bumps.py", "--SWEs",
                         "final_time=0.5 dt_output=0.1 structured=False he=2.0 dam_x_location=16.05",
                         "dam3bumps_stored.ymf", "convex_limited -- split, dispatched to swe SW2DCV", "h_u_t6"),
    "dam3Bumps": ("SWFlow", "dam3Bumps.py", "--SWEs", "final_time=0.5 dt_output=0.1 structured=False he=2.0 dam_x_location=16.05",
                  "dam3bumps.ymf", "convex_limited -- split, dispatched to swe SW2DCV", "h_u_t6"),
    # the same dam break with open (outflow) boundaries: SWFlow's reflectingBCs off, no Dirichlet data; the
    # rarefaction leaves through x = 0 within the five seconds
    "dam3Bumps_open": ("SWFlow", "dam3Bumps.py", "--SWEs",
                       "final_time=5.0 dt_output=1.0 structured=False he=2.0 dam_x_location=16.05 "
                       "reflecting_BCs=False", "dam3bumps_open.ymf", "convex_limited -- split, dispatched to swe SW2DCV",
                       "h_u_t6"),
    # a state on part of the boundary (ymf round 7). `part`: the discharge's x component on x = 0 and the depth on
    # x = 25, `component`: its y component on the whole boundary (ymf's split then gives each entry `components` too) (y = 0 with nothing else imposed), the deck's
    # transcritical bump on its structured mesh
    "transcritical_bump_part": ("dispatch", "transcritical_bump.py", "--SWEs", "final_time=0.5 dt_output=0.1",
                                "transcritical_bump.ymf", "convex_limited -- split, dispatched to swe SW2DCV",
                                "h_u_t6"),
    # the solitary wave over a step: `atan` in the bed, the normal discharge stated on the parts x = +-15 and
    # y = 0, 2 (the deck's Dirichlet nodes), nothing else
    "santos_step": ("SWFlow", "santos_step.py", "--SWEs", "sw_model=0 final_time=0.5 dt_output=0.1",
                    "santos_step.ymf", "convex_limited -- split, dispatched to swe SW2DCV", "h_u_t6"),
    # the same wave with the dispersive model (sw_model 1): h w starts from an expression in the model's coefficients
    "santos_step_dispersive": ("SWFlow", "santos_step.py", "--SWEs", "sw_model=1 final_time=0.5 dt_output=0.1",
                               "santos_step_dispersive.ymf",
                               "relaxed_convex_limited -- split, dispatched to gn GN_SW2DCV", "h_u_t6"),
    # the conical island (Briggs's case C) with the dispersive model: a bed that is a function of the radius, the discharge
    # stated on both pairs of sides; and a well-balancing run, the depth and the discharge stated on x = 0, 30, whose exact
    # solution (`solution_paths.analytical`) the archive holds beside each output as the deck's does
    "conical_island": ("SWFlow", "conical_island.py", "--SWEs", "sw_model=1 final_time=1.0 dt_output=0.2 refinement=4",
                       "conical_island.ymf", "relaxed_convex_limited -- split, dispatched to gn GN_SW2DCV", "h_u_t6"),
    "wet_well_balancing": ("SWFlow", "wet_well_balancing.py", "--SWEs", "sw_model=1 final_time=1.0 dt_output=0.2 cfl=0.33",
                           "wet_well_balancing.ymf", "relaxed_convex_limited -- split, dispatched to gn GN_SW2DCV",
                           "h_t6"),                     # still water: the depth is what there is to compare
    # a longer run (12 s on 40 x 40 cells) in which the wave reaches the walls: the discharge's states are exercised, not
    # only read (the test checks the depth at the wall x = 25 has moved); and case B (which_case=1, the smaller wave),
    # with the deck's eight point gauges on the depth (want_gauges)
    "conical_island_long": ("SWFlow", "conical_island.py", "--SWEs",
                            "sw_model=1 final_time=12.0 dt_output=2.4 refinement=3", "conical_island_long.ymf",
                            "relaxed_convex_limited -- split, dispatched to gn GN_SW2DCV", "h_u_t6"),
    "conical_island_case_b": ("SWFlow", "conical_island.py", "--SWEs",
                              "sw_model=1 final_time=12.0 dt_output=2.4 refinement=3 which_case=1 want_gauges=True",
                              "conical_island_case_b.ymf",
                              "relaxed_convex_limited -- split, dispatched to gn GN_SW2DCV", "h_u_t6"),
    # a state on a region of mesh tags (`tags: [left]`) of a stored mesh, the outflow on the other three tags: the mesh of the
    # deck's own run, read with genMesh off, the deck's x = 0 against the tag's nodes
    "box_inflow_stored": ("dispatch", "box_inflow.py", "--SWEs", "final_time=1.0 dt_output=0.2 he=4.0",
                          "box_inflow_stored.ymf", "convex_limited -- split, dispatched to swe SW2DCV", "h_u_t6"),
    # `excluding`: the outflow set holds on the boundary less the part x = 0 where the state is (a box_inflow.py deck:
    # obstacle_flow's boundary without the cylinder); the rest of the boundary is SWFlow's outflow
    "box_inflow_excluding": ("dispatch", "box_inflow.py", "--SWEs", "final_time=1.0 dt_output=0.2 he=4.0",
                             "box_inflow.ymf", "convex_limited -- split, dispatched to swe SW2DCV", "h_u_t6"),
    # SWFlow's structured mesh (mesh: {cells: 49} is the deck's nnx = nny = 50) on a flat bed with walls
    "circular_dam_structured": ("SWFlow", "circular_damBreak.py", "--SWEs",
                                "sw_model=0 final_time=2.0 dt_output=0.4", "circular_dam.ymf",
                                "convex_limited -- split, dispatched to swe SW2DCV", "h_u_t6"),
}


#: how far the moving field must move, where the case's is a small wave (the solitary wave's discharge)
MOVED = {"santos_step": 0.01, "santos_step_dispersive": 0.01, "conical_island_long": 0.01,
         "conical_island_case_b": 0.01}


#: the cases whose spec and deck agree to rounding, not bitwise, and how closely (rtol, atol): ymf folds the spec's
#: constants and simplifies it (a bed 0.1 (0.5 + atan(x/0.075)/pi) is evaluated as 0.1 atan(13.33 x)/pi + 0.05), so its
#: values differ from the deck's expression in the last digit or two, which the solution carries
TOLERANCE = {"santos_step": (1e-9, 1e-13), "santos_step_dispersive": (1e-9, 1e-13), "conical_island": (1e-9, 1e-13),
             "conical_island_long": (1e-9, 1e-13), "conical_island_case_b": (1e-9, 1e-13)}


#: the cases whose wave reaches a wall (the dataset of the nodes' coordinates names the wall: the largest x)
WALL_REACHED = {"conical_island_long": ("nodesSpatial_Domain0",), "conical_island_case_b": ("nodesSpatial_Domain0",)}

#: gauge files by case. The deck's gauge is active in (0.01, T) (its `activeTime`), and so is the spec's (ymf's gauge
#: `active_time`): the two files are compared whole, the rows before t = 0.01 are in neither
GAUGE_FILES = {"conical_island_case_b": "island_wave_gauges.csv"}


def _ymf_has_gauge_window():
    """ymf with a gauge's `active_time` (ymf after 0.3.5)."""
    import ymf.schema
    with open(ymf.schema.__file__, encoding="utf-8") as f:
        return "active_time" in f.read()


def _same_gauge_rows(theirs, ours, rtol=1e-9, atol=1e-13):
    """The gauge file of the spec equals the deck's (to the tolerance the case's arrays do), whole: the same header (the
    gauges' positions), the same steps and times, the depths at the same points."""
    their_lines, our_lines = theirs.read_text().splitlines(), ours.read_text().splitlines()
    assert len(their_lines) > 100
    assert their_lines[0] == our_lines[0]
    assert len(their_lines) == len(our_lines)
    ours_rows = numpy.array([[float(v) for v in line.split(",")] for line in our_lines[1:]])
    expected = numpy.array([[float(v) for v in line.split(",")] for line in their_lines[1:]])
    assert ours_rows[0, 0] >= 0.01                                  # the window opened at t = 0.01: no earlier row
    assert numpy.allclose(ours_rows, expected, rtol=rtol, atol=atol)


#: the prefix of the mesh files a deck's own run writes, for the cases that read it (`*_stored`)
STORED_PREFIX = {"box_inflow_stored": "box_inflow"}


def _params():
    return [pytest.param(case, ranks, id="%s-%d" % (case, ranks)) for case in sorted(CASES) for ranks in (1, 2)]


@pytest.mark.parametrize("case, ranks", _params())
def test_the_spec_runs_the_deck_bitwise(tmp_path, case, ranks):
    if ranks > 1 and MPIEXEC is None:
        pytest.skip("mpiexec not available")
    if case in GAUGE_FILES and not _ymf_has_gauge_window():
        pytest.skip("this ymf has no gauge active_time (ymf after 0.3.5)")
    folder, script, flag, options, spec_file, banner, moving = CASES[case]
    deck, spec = tmp_path / "deck", tmp_path / "spec"
    deck.mkdir()
    spec.mkdir()
    # the deck meshes in (or beside) its own directory: a copy, so the stored mesh files stay as they are
    shutil.copy(os.path.join(os.path.dirname(HERE), folder, script), str(deck))
    spec_path = os.path.join(HERE, spec_file)
    if "{he}" in options:
        # a stored mesh: the deck reads meshDambreak beside itself, the spec names it by path (MESH_PREFIX), and the
        # deck's he is the element size the run measures on the mesh (its longest edge)
        from proteus.DispatchRun import stored_element_size
        stored = os.path.join(DECKS, "meshDambreak")
        for suffix in (".node", ".ele", ".edge", ".poly"):
            shutil.copy(stored + suffix, str(deck / ("meshDambreak" + suffix)))
        measured = stored_element_size(stored)
        he = measured / 3.22
        while 3.22 * he != measured and 3.22 * he < measured * (1 + 1e-9):      # the deck's he is 3.22 * opts.he
            he = numpy.nextafter(he, 1.0)
        options = options.replace("{he}", repr(float(he)))
        for name in os.listdir(HERE):
            if name.endswith(".ymf"):
                shutil.copy(os.path.join(HERE, name), str(spec / name))
        text = (spec / spec_file).read_text().replace("MESH_PREFIX", stored)
        (spec / spec_file).write_text(text)
        spec_path = str(spec / spec_file)
    ran = _run(_parun() + [flag, script, "-l1", "-C", options], deck, ranks)
    assert ran.returncode == 0, ran.stdout[-3000:] + ran.stderr[-3000:]
    if "{he}" not in CASES[case][3] and case.endswith("_stored"):
        # the mesh the deck just made, read by the spec
        for name in os.listdir(HERE):
            if name.endswith(".ymf"):
                shutil.copy(os.path.join(HERE, name), str(spec / name))
        text = (spec / spec_file).read_text().replace("MESH_PREFIX", str(deck / STORED_PREFIX.get(case, "dam3bumps")))
        (spec / spec_file).write_text(text)
        spec_path = str(spec / spec_file)
    ran = _run([sys.executable, "-m", "proteus.cli", "run", spec_path, "--outdir", str(spec)],
               spec, ranks)
    assert ran.returncode == 0, ran.stdout[-3000:] + ran.stderr[-3000:]
    assert banner in ran.stdout
    if case.endswith("_stored"):
        # the run's record says the mesh was read, not made (bitwise equal arrays cannot tell: it is the same mesh)
        (record,) = [f for f in os.listdir(str(spec)) if f.endswith(".archive.ymf")]
        assert "mesh: stored " in (spec / record).read_text()
    (archive,) = [f for f in os.listdir(str(spec)) if f.endswith(".h5")]
    expected = _arrays(deck / (script[:-3] + ".h5"), script[:-3])
    found = _arrays(spec / archive, archive[:-3])
    assert sorted(found) == sorted(expected)
    assert float(numpy.abs(found[moving]).max()) > MOVED.get(case, 0.1)          # the water moved
    if case.endswith("_gauges"):
        # the gauge files, written by the same Gauges objects: equal as text, and not empty
        for gauge_file in ("height1.csv", "height2.csv", "pressure.csv"):
            theirs, ours = (deck / gauge_file).read_text(), (spec / gauge_file).read_text()
            assert theirs.count("\n") > 3, gauge_file
            assert ours == theirs, gauge_file
    if case in WALL_REACHED:
        # the wave reached the wall: the depth on its nodes is not what it was at t = 0 (so the states there were applied)
        wall = found[WALL_REACHED[case][0]][:, 0] == found[WALL_REACHED[case][0]][:, 0].max()
        first, last = found["h_t0"][wall], found["h_t6"][wall]
        assert float(numpy.abs(last - first).max()) > 1e-3
    if case in GAUGE_FILES:
        _same_gauge_rows(deck / GAUGE_FILES[case], spec / GAUGE_FILES[case])
    if case in TOLERANCE:
        rtol, atol = TOLERANCE[case]
        # (the solver state is a pickled record of the same floats: bytes, which a tolerance cannot compare)
        different = [key for key in expected if not key.startswith("solver_state/") and not (
                numpy.array_equal(found[key], expected[key]) or (
            found[key].dtype.kind == "f" and numpy.allclose(found[key], expected[key], rtol=rtol, atol=atol)))]
        assert not different, "%d of %d datasets differ by more than %s: %s" % (len(different), len(expected),
                                                                                TOLERANCE[case], different[:10])
        # and the bed itself, the one the atan reaches, to rounding
        assert numpy.abs(found["bathymetry_t0"] - expected["bathymetry_t0"]).max() <= 4e-17
        return
    different = [key for key in expected if not numpy.array_equal(found[key], expected[key])]
    assert not different, "%d of %d datasets differ: %s" % (len(different), len(expected), different[:10])


def _stored_split(tmp_path, mutate=None):
    """ymf's split of the stored-mesh dam break (MESH_PREFIX replaced), for the realizer's data-only parts."""
    from ymf.closure import load, plain
    from ymf.symbolic.split import split_problem
    for name in os.listdir(HERE):
        if name.endswith(".ymf"):
            shutil.copy(os.path.join(HERE, name), str(tmp_path / name))
    spec = tmp_path / "dambreak_short_stored.ymf"
    spec.write_text(spec.read_text().replace("MESH_PREFIX", os.path.join(DECKS, "meshDambreak")))
    doc, _, _ = load(str(spec))
    doc = plain(doc)
    if mutate:
        mutate(doc)
    return doc, split_problem(doc, "level_set_five")


def test_a_stored_mesh_is_read_not_made(tmp_path):
    """The file domain's tank: genMesh off, the polyfile the stored prefix, the element size measured on the mesh,
    each side's setter chosen from the flags the mesh stores (walls = bottom, right, left; top = atmosphere)."""
    from proteus.DispatchRun import _tank, stored_element_size, tank_sides

    class Comm(object):
        def isMaster(self):
            raise AssertionError("a stored mesh writes no PSLG")

        def barrier(self):
            pass
    _, split = _stored_split(tmp_path)
    sides = tank_sides(split)
    assert {s: v[1] for s, v in sides.items()} == {"y+": "setAtmosphere", "x+": "setFreeSlip", "x-": "setFreeSlip",
                                                    "y-": "setFreeSlip"}
    assert {s: v[0] for s, v in sides.items()} == {"y+": "top", "x+": "walls", "x-": "walls", "y-": "walls"}
    domain, _ = _tank(split, stored_element_size(os.path.join(DECKS, "meshDambreak")), "x", str(tmp_path), Comm())
    assert domain.MeshOptions.genMesh is False
    assert domain.polyfile == os.path.join(DECKS, "meshDambreak")
    assert abs(stored_element_size(os.path.join(DECKS, "meshDambreak")) - 0.45) < 1e-12


def test_a_stored_mesh_whose_file_is_missing_is_refused(tmp_path):
    from proteus.DispatchRun import RealizeError, _tank

    def move(doc):
        doc["model"]["strong_form"]["domain"]["path"] = str(tmp_path / "nowhere")
    _, split = _stored_split(tmp_path, move)
    with pytest.raises(RealizeError, match="does not exist"):
        _tank(split, 0.1, "x", str(tmp_path), None)


def test_a_stored_mesh_in_another_format_is_refused(tmp_path):
    from proteus.DispatchRun import RealizeError, tank_sides

    def other(doc):
        doc["model"]["strong_form"]["domain"]["format"] = "hex"
    _, split = _stored_split(tmp_path, other)
    with pytest.raises(RealizeError, match="stored triangle/tetgen mesh"):
        tank_sides(split)


def test_a_relaxation_auxiliary_starts_from_the_depth_it_is_an_expression_of():
    from proteus.DispatchRun import RealizeError, _AuxiliaryInitial

    class Depth(object):
        def uOfXT(self, X, t):
            return 1.5 + X[0]
    assert _AuxiliaryInitial("h^2", "h", Depth(), 2).uOfXT((0.5, 0.0), 0.0) == 4.0
    assert _AuxiliaryInitial("0", "h", Depth(), 2).uOfXT((0.5, 0.0), 0.0) == 0.0
    assert _AuxiliaryInitial("h x", "h", Depth(), 2).uOfXT((0.5, 0.0), 0.0) == 1.0
    with pytest.raises(RealizeError, match="unknown name 'u'"):
        _AuxiliaryInitial("u^2", "h", Depth(), 2)
    # the model's coefficients are names too, as ymf resolves them (here a number and a function of x)
    import sympy
    x = sympy.Symbol("x", real=True)
    coefficients = {"c": sympy.Float(2.0), "H": 1 + x}
    assert _AuxiliaryInitial("c h H", "h", Depth(), 2, coefficients).uOfXT((0.5, 0.0), 0.0) == 2.0 * 2.0 * 1.5


def test_cells_per_axis_reach_the_solver_that_takes_them_and_are_refused_by_the_one_that_does_not():
    from proteus.cli.ymfrun import cells_along_x, one_count
    assert cells_along_x({"x": 80, "y": 40}) == 80 and cells_along_x(49) == 49
    assert one_count(49, "d") == 49 and one_count({"x": 8, "y": 8}, "d") == 8
    with pytest.raises(ValueError, match="unequal per axis"):
        one_count({"x": 80, "y": 40}, "adr_box")


def _split_of(name, entry, mutate=None):
    from ymf.closure import load, plain
    from ymf.symbolic.split import split_problem
    doc, _, _ = load(os.path.join(HERE, name))
    doc = plain(doc)
    if mutate:
        mutate(doc)
    return split_problem(doc, entry)


def test_a_squared_initial_value_is_the_product_the_deck_computes():
    """ymf's ``**2`` on one point is the C library's pow(u, 2.0), not u*u, for about one double in 800; the deck squares
    arrays, which multiplies. The initial level set of the 3-D dam break must equal the deck's at every point, including
    the ones where the two differ (the chewbacca nightly's TetGen mesh has such a node: 38 of 95 datasets differed)."""
    from proteus.DispatchRun import _field, exact_squares
    split = _split_of("dambreak3d_short.ymf", "level_set_five")
    code = split["initial"]["φ"]
    assert "**2" in code
    column = (1.2, 0.5, 0.6)

    def deck(x):
        d = numpy.array([x[0] - column[0], x[1] - column[1], x[2] - column[2]])
        if (d <= 0.0).all():
            return float(d.max())
        return float(numpy.sqrt((numpy.maximum(d, 0.0)**2).sum()))

    field = _field(code, 3)
    # points whose scalar pow(u, 2.0) is not u*u, found rather than listed: the C library decides
    hits = [i for i in range(1, 4000) if (numpy.float64(1.2 + i * 1e-3) - 1.2)**2 != numpy.square(numpy.float64(1.2 + i * 1e-3) - 1.2)]
    if not hits:
        pytest.skip("this C library's pow(u, 2.0) equals u*u on every probe point: nothing to tell the two apart")
    for i in hits[:200]:
        point = numpy.array([1.2 + i * 1e-3, 0.77, 0.9])
        assert float(field.uOfXT(point, 0.0)) == deck(point), point
    assert exact_squares("(x - 1)**2 + y**3 + (z)**2.0 + t**(2) + w**p") == \
        "numpy.square(x - 1) + y ** 3 + numpy.square(z) + numpy.square(t) + w ** p"


def test_a_3d_tank_sets_one_setter_per_face():
    from proteus.DispatchRun import _tank, tank_sides

    class Comm(object):
        def isMaster(self):
            return False

        def barrier(self):
            pass
    split = _split_of("dambreak3d_short.ymf", "level_set_five")
    sides = tank_sides(split)
    assert {s: v[1] for s, v in sides.items()} == {"x-": "setFreeSlip", "x+": "setFreeSlip", "y-": "setFreeSlip",
                                                    "y+": "setFreeSlip", "z-": "setFreeSlip", "z+": "setAtmosphere"}
    assert {s: v[0] for s, v in sides.items()} == {"x-": "walls", "x+": "walls", "y-": "walls", "y+": "walls",
                                                    "z-": "walls", "z+": "top"}
    domain, _ = _tank(split, 0.4, "x", "/tmp", Comm())
    assert domain.nd == 3 and domain.MeshOptions.triangleOptions == "VApq1.35q12feena1.066667e-02"


def test_a_3d_face_in_two_regions_or_none_is_refused():
    from proteus.DispatchRun import RealizeError, tank_sides

    def split_the_wall(doc):
        # y = 1 now belongs to a region of its own that is not a whole face of the sets: z = 0 loses its region
        doc["model"]["strong_form"]["boundary_regions"][0]["where"] = "x = 0 or x = 3.22 or y = 0 or y = 1"
    split = _split_of("dambreak3d_short.ymf", "level_set_five", split_the_wall)
    with pytest.raises(RealizeError, match="side z- of the tank is in no boundary region"):
        tank_sides(split)


def test_gauges_are_built_for_the_model_that_solves_their_fields_and_refused_otherwise():
    from proteus.DispatchRun import RealizeError, gauge_objects
    owners = {"clsvof": ({"unknowns": {"φ": ["φ"]}}, [("φ", "clsvof")]),
              "flow": ({"unknowns": {"v": ["v_0", "v_1"]}}, [("v_0", "u"), ("v_1", "v")])}

    def doc(*gauges):
        return {"model": {"gauges": list(gauges)}}
    point = {"name": "p", "kind": "point", "fields": ["v"], "points": [[1.0, 2.0]], "file": "p.csv"}
    built = gauge_objects(doc(point), owners)
    (gauge,) = built["flow"]
    assert gauge.fileName == "p.csv" and sorted(gauge.fields) == ["u", "v"]
    assert list(gauge.points) == [(1.0, 2.0, 0.0)]            # padded to three coordinates
    # ymf's `active_time` is the deck's activeTime (a line and a line integral too); none is the whole run
    assert gauge.activeTime is None
    (windowed,) = gauge_objects(doc(dict(point, active_time=[0.01, 12])), owners)["flow"]
    assert windowed.activeTime == (0.01, 12.0)
    line = {"name": "l", "kind": "line", "fields": ["φ"], "lines": [[[0.0, 0.0], [1.0, 0.0]]], "active_time": [1, 2]}
    (lined,) = gauge_objects(doc(line), owners)["clsvof"]
    assert lined.activeTime == (1.0, 2.0)
    for bad in ([1.0], [2.0, 1.0], [1.0, 1.0], [0, 1, 2]):
        with pytest.raises(RealizeError, match=r"gauge p: active_time is a window \[t0, t1\] with t0 < t1"):
            gauge_objects(doc(dict(point, active_time=bad)), owners)
    with pytest.raises(RealizeError, match="boundary_integral kind is not run through dispatch"):
        gauge_objects(doc({"name": "f", "kind": "boundary_integral", "tags": ["a"], "quantities": ["force"]}), owners)
    with pytest.raises(RealizeError, match="no sub-problem solves T"):
        gauge_objects(doc(dict(point, fields=["T"])), owners)
    with pytest.raises(RealizeError, match="one gauge is one file on one model"):
        gauge_objects(doc(dict(point, fields=["v", "φ"])), owners)


def test_a_shallow_water_gauge_samples_the_depth(tmp_path):
    """A point gauge on h goes on SWFlow's n module and writes its file: the dam's depth (1.8 m) at its centre at
    t = 0, with a row per step."""
    ran = _run([sys.executable, "-m", "proteus.cli", "run", os.path.join(HERE, "circular_dam_gauges.ymf"),
                "--outdir", str(tmp_path), "--cells", "9"], tmp_path, 1)
    assert ran.returncode == 0, ran.stdout[-3000:] + ran.stderr[-3000:]
    rows = (tmp_path / "depth.csv").read_text().splitlines()
    assert "h [       10        10         0]" in rows[0] and len(rows) > 10
    assert abs(float(rows[1].split(",")[1]) - 1.8) < 1e-12


# a state on part of the boundary (ymf round 7): what the realizer reads of ymf's split, node by node

def _boundary_of(conditions, split=None):
    """shallow_water_boundary of the transcritical bump's split with its boundary conditions replaced."""
    import copy
    from proteus.DispatchRun import shallow_water_boundary
    split = copy.deepcopy(split or _split_of("transcritical_bump.ymf", "convex_limited"))
    split["subproblems"][0]["boundary_conditions"] = conditions
    return shallow_water_boundary(split)


def _imposed(boundary, node, flag=1):
    """{SWFlow variable: value} the boundary data give at the boundary node ``node``."""
    from proteus.DispatchRun import SHALLOW_WATER_VARIABLES, _state_function
    out = {}
    for variable in SHALLOW_WATER_VARIABLES + ("h_times_eta", "h_times_w", "h_times_beta"):
        given = _state_function(variable, boundary["states"])(node, flag)
        if given is not None:
            out[variable] = given(node, 0.0)
    return out


def test_parts_and_components_give_the_nodes_their_states():
    split = _split_of("transcritical_bump.ymf", "convex_limited")
    boundary = _boundary_of(split["subproblems"][0]["boundary_conditions"], split)
    assert (boundary["name"], boundary["reflectingBCs"]) == ("free (the states only)", False)
    # the discharge's y component on the whole boundary, its x component on x = 0, the depth on x = 25
    assert _imposed(boundary, (0.0, 0.5, 0.0)) == {"x_mom": 0.18, "y_mom": 0.0}
    assert _imposed(boundary, (12.5, 0.0, 0.0)) == {"y_mom": 0.0}
    assert _imposed(boundary, (25.0, 1.0, 0.0)) == {"water_height": 0.28205279813802181, "y_mom": 0.0}
    assert _imposed(boundary, (1e-12, 0.5, 0.0)) == {"x_mom": 0.18, "y_mom": 0.0}       # within tol of x = 0
    assert _imposed(boundary, (1e-3, 0.5, 0.0)) == {"y_mom": 0.0}                      # not


def test_components_name_what_a_state_acts_on_without_a_cartesian_component():
    split = _split_of("transcritical_bump.ymf", "convex_limited")
    conditions = split["subproblems"][0]["boundary_conditions"]
    assert [c.get("component") for c in conditions] == ["y", "x", None]
    assert [c["components"] for c in conditions] == [["q_1"], ["q_0"], ["h"]]
    for c in conditions:
        c.pop("component", None)
    assert _imposed(_boundary_of(conditions, split), (0.0, 0.5, 0.0)) == {"x_mom": 0.18, "y_mom": 0.0}
    # a whole vector (a value for each component) with a part: both of its components
    both = [{"region": "all", "part": "(abs(x) <= tol)", "variable": "q", "type": "dirichlet", "kind": "strong",
             "components": ["q_0", "q_1"], "value": {"q_0": "1.5", "q_1": "0"}, "where": None}]
    assert _imposed(_boundary_of(both, split), (0.0, 0.5, 0.0)) == {"x_mom": 1.5, "y_mom": 0.0}


def test_a_treatment_excluding_the_part_of_a_state_is_the_rest_of_the_boundary():
    split = _split_of("box_inflow.ymf", "convex_limited")
    conditions = split["subproblems"][0]["boundary_conditions"]
    treatment = [c for c in conditions if c.get("excluding")]
    assert [c["excluding"] for c in treatment] == [["(abs(x) <= tol)"]]       # what the outflow set expands to
    boundary = _boundary_of(conditions, split)
    assert (boundary["name"], boundary["reflectingBCs"]) == ("outflow", False)
    assert _imposed(boundary, (0.0, 3.0, 0.0)) == {"water_height": 1.0, "x_mom": 1.5, "y_mom": 0.0}
    assert _imposed(boundary, (40.0, 3.0, 0.0)) == {}
    # an exclusion no state is stated on is refused, rather than dropped
    stray = [dict(c, excluding=["(abs(x - 40) <= tol)"]) if c.get("excluding") else c for c in conditions]
    with pytest.raises(Exception, match="excludes .*abs\\(x - 40\\).*no state is stated"):
        _boundary_of(stray, split)


def test_a_condition_holds_where_its_region_and_part_do_and_its_excluded_parts_do_not():
    from proteus.DispatchRun import _holds
    entry = {"where": "x >= 1 - tol", "flags": [2, 4], "part": "y <= 0.5 + tol", "excluding": ["abs(y) <= tol"]}
    holds = _holds(entry, 2, 1e-8)
    assert holds((2.0, 0.25), 2) and holds((1.0, 0.5), 4)
    assert not holds((0.5, 0.25), 2)                       # outside the region
    assert not holds((2.0, 0.25), 3)                       # another mesh tag
    assert not holds((2.0, 0.75), 2)                       # off the part
    assert not holds((2.0, 0.0), 2)                        # in an excluded part
    assert _holds({}, 2, 1e-8)((3.0, 4.0))                 # nothing stated: the whole boundary


def test_what_the_realizer_cannot_impose_on_a_shallow_water_boundary_is_refused():
    import copy
    from proteus.DispatchRun import RealizeError
    split = _split_of("transcritical_bump.ymf", "convex_limited")
    state = split["subproblems"][0]["boundary_conditions"][1]

    def refused(entries, text):
        with pytest.raises(RealizeError, match=text):
            _boundary_of(entries, split)
    refused([dict(state, value="sin(t)")], "not a number")
    refused([dict(state, kind="weak")], "strongly")
    refused([dict(state, value=None)], "one number per component")
    refused([dict(state, trace={"of": "q", "via": "other", "at": "previous_step"})], "trace of another sub-problem")
    refused([], "none SWFlow imposes")
    wall = {"region": "all", "variable": "q", "type": "neumann", "components": ["q_0", "q_1"], "where": None,
            "value": {"q_0": "0.0", "q_1": "0.0"}}
    refused([state, dict(wall, part="(abs(x) <= tol)")], "one boundary treatment on the whole boundary")
    refused([state, dict(wall, where="x > 1")], "one boundary treatment on the whole boundary")
    refused([dict(state, component="z", components=None)], "no z component")


def test_the_dispersive_familys_auxiliaries_take_the_states_of_the_depth_and_the_discharge():
    from proteus.DispatchRun import auxiliary_states
    split = _split_of("transcritical_bump.ymf", "convex_limited")
    boundary = _boundary_of(split["subproblems"][0]["boundary_conditions"], split)
    derived = auxiliary_states(boundary["states"])
    both = dict(boundary, states=boundary["states"] + derived)
    # h eta = h^2 and h w = 0 where the depth is given (x = 25), h beta the discharge's x component where it is (x = 0)
    assert _imposed(both, (25.0, 0.5, 0.0)) == {"water_height": 0.28205279813802181, "y_mom": 0.0,
                                                 "h_times_eta": 0.28205279813802181 ** 2, "h_times_w": 0.0}
    assert _imposed(both, (0.0, 0.5, 0.0)) == {"x_mom": 0.18, "y_mom": 0.0, "h_times_beta": 0.18}


def test_a_two_phase_side_takes_no_part_exclusion_or_trace():
    import copy
    from proteus.DispatchRun import RealizeError, tank_sides
    split = _split_of("dambreak_short.ymf", "level_set_five")
    tank_sides(split)
    for word, entry in (("part", "x <= 0.1"), ("excluding", ["x <= 0.1"]),
                        ("trace", {"of": "φ", "via": "rdls", "at": "previous_step"})):
        changed = copy.deepcopy(split)
        changed["subproblems"][0]["boundary_conditions"][0][word] = entry
        with pytest.raises(RealizeError, match=word):
            tank_sides(changed)


def test_a_level_sets_boundary_value_from_a_traces_is_dispatched_and_refused_by_the_tank():
    """ymf round 7's `trace`: the level set's weak boundary value at the top is the redistancing's trace at the previous
    step. Dispatch maps the discretization as it does without (the trace names a sub-problem, it is no model option);
    the tank sets one BC_RANS setter per side and has nothing to take it, so the realizer refuses it by name: the
    penalty form is the generator's (C19)."""
    from proteus.Dispatch import dispatch
    from proteus.DispatchRun import RealizeError, tank_sides
    from ymf.closure import load, plain

    def traced(doc):
        strong = doc["model"]["strong_form"]
        strong["boundary_sets"] = [b for b in strong["boundary_sets"] if b["region"] != "top"]
        strong["boundary_conditions"] = [
            {"region": "top", "variable": "p", "type": "dirichlet", "value": 0.0},
            {"region": "top", "variable": "φ", "type": "dirichlet", "imposed": "weak",
             "trace": {"of": "φ", "via": "rdls", "at": "previous_step"}}]
    doc, _, _ = load(os.path.join(HERE, "dambreak_short.ymf"))
    doc = plain(doc)
    plain_found = dispatch(doc, "level_set_five")
    traced(doc)
    assert [m.module for m in dispatch(doc, "level_set_five").models] == [m.module for m in plain_found.models]
    split = _split_of("dambreak_short.ymf", "level_set_five", traced)
    assert [c["trace"] for c in split["subproblems"][2]["boundary_conditions"]] == \
        [{"of": "φ", "via": "rdls", "at": "previous_step"}]            # on ncls, none on rdls itself
    with pytest.raises(RealizeError, match="trace.*another sub-problem's trace"):
        tank_sides(split)


def _stored_box_split(tmp_path, mutate=None):
    """ymf's split of box_inflow_stored.ymf (MESH_PREFIX a prefix beside it, the realizer reads only the .node/.ele
    names when it builds, not when it reads the boundary)."""
    from ymf.closure import load, plain
    from ymf.symbolic.split import split_problem
    for name in os.listdir(HERE):
        if name.endswith(".ymf"):
            shutil.copy(os.path.join(HERE, name), str(tmp_path / name))
    spec = tmp_path / "box_inflow_stored.ymf"
    spec.write_text(spec.read_text().replace("MESH_PREFIX", str(tmp_path / "box_inflow")))
    doc, _, _ = load(str(spec))
    doc = plain(doc)
    if mutate:
        mutate(doc)
    return split_problem(doc, "convex_limited")


def test_a_state_on_a_region_of_mesh_tags_holds_on_the_nodes_of_those_tags(tmp_path):
    """`tags: [left]` is flag 4 of the stored mesh (boundary_tags): the inflow state holds on the nodes SWFlow calls
    with flag 4 and on none of the others, wherever they are; the outflow on the other three tags is reflectingBCs off."""
    from proteus.DispatchRun import shallow_water_boundary
    boundary = shallow_water_boundary(_stored_box_split(tmp_path))
    assert (boundary["name"], boundary["reflectingBCs"]) == ("outflow", False)
    assert _imposed(boundary, (0.0, 5.0), flag=4) == {"water_height": 1.0, "x_mom": 1.5, "y_mom": 0.0}
    assert _imposed(boundary, (0.0, 0.0), flag=1) == {}              # a corner of the bottom tag, x = 0 as it is
    assert _imposed(boundary, (40.0, 5.0), flag=2) == {} and _imposed(boundary, (20.0, 10.0), flag=3) == {}
    assert _imposed(boundary, (0.0, 5.0), flag=None) == {}


def test_the_treatment_and_the_stated_tags_must_cover_every_tag_of_the_mesh(tmp_path):
    from proteus.DispatchRun import RealizeError, shallow_water_boundary

    def uncovered(doc):                       # the outflow region loses `top`: no condition says what holds there
        for region in doc["model"]["strong_form"]["boundary_regions"]:
            if region["name"] == "rest":
                region["tags"] = ["bottom", "right"]
    with pytest.raises(RealizeError, match="every boundary tag of the mesh"):
        shallow_water_boundary(_stored_box_split(tmp_path, uncovered))


# the discretization's quadrature degree and a weakly imposed state (ymf 0.3.4): read, or refused by name

def _entry_of(doc, name):
    return next(d for d in doc["solution_paths"]["discretizations"] if d["name"] == name)


def _realized(name, entry, tmp_path, realization, mutate=None):
    """dispatch + realize of one discretization of a spec (a plain, composed document, ``mutate`` applied first)."""
    from ymf.closure import load, plain
    from ymf.symbolic.split import split_problem
    from proteus import DispatchRun
    from proteus.Dispatch import dispatch
    doc, _, _ = load(os.path.join(HERE, name))
    doc = plain(doc)
    if mutate:
        mutate(doc)
    found, split = dispatch(doc, entry), split_problem(doc, entry)
    with DispatchRun.petsc_options_restored():
        return found, DispatchRun.realize(doc, found, split, realization, "quadrature", str(tmp_path), 1)


def _quadrature(degree):
    def mutate(doc):
        for entry in doc["solution_paths"]["discretizations"]:
            entry["quadrature"] = {"degree": degree}
    return mutate


def test_a_stated_quadrature_degree_is_the_shallow_water_rule(tmp_path):
    found, plain_run = _realized("circular_dam.ymf", "convex_limited", tmp_path, {"cells": 9})
    assert found.models[0].numerics["quadrature_order"] == 3
    (n,) = plain_run.nList
    assert (n.elementQuadrature.order, n.elementBoundaryQuadrature.order) == (3, 3)
    found, run = _realized("circular_dam.ymf", "convex_limited", tmp_path, {"cells": 9}, _quadrature(5))
    assert found.models[0].numerics["quadrature_order"] == 5 and found.models[0].sources["quadrature_order"] == "spec"
    (n,) = run.nList
    assert (n.elementQuadrature.order, n.elementBoundaryQuadrature.order) == (5, 5)


def test_a_stated_quadrature_degree_is_every_two_phase_models_rule(tmp_path):
    found, run = _realized("dambreak_short.ymf", "level_set_five", tmp_path, {"h": 0.2576}, _quadrature(4))
    assert {m.numerics["quadrature_order"] for m in found.models} == {4}
    assert len(run.nList) == 5
    assert {(n.elementQuadrature.order, n.elementBoundaryQuadrature.order) for n in run.nList} == {(4, 4)}
    found, run = _realized("dambreak_short.ymf", "level_set_five", tmp_path, {"h": 0.2576})
    assert {n.elementQuadrature.order for n in run.nList} == {3}


def test_a_quadrature_degree_that_is_not_a_positive_integer_is_refused():
    from ymf.closure import load, plain
    from proteus.Dispatch import DispatchError, dispatch
    doc, _, _ = load(os.path.join(HERE, "circular_dam.ymf"))
    doc = plain(doc)
    for bad in (0, -1, 2.5):
        _entry_of(doc, "convex_limited")["quadrature"] = {"degree": bad}
        with pytest.raises(DispatchError, match="degree: a positive integer"):
            dispatch(doc, "convex_limited")


def _flow_velocity_conditions(split, kind=None):
    return [c for sub in split["subproblems"] for c in sub["boundary_conditions"]
            if sub["name"] == "flow" and c["variable"] == "v" and c["type"] == "dirichlet" and
            (kind is None or c.get("kind") == kind)]


def test_a_weak_velocity_conditions_penalty_is_the_apps_nitsche_constant():
    """RANS2P/RANS3PF impose velocity data by a Nitsche penalty eb_penalty_constant / h: a weak velocity condition's
    `penalty` is that constant (what the weak spec states in place of the proteus: hint), and what disagrees is refused."""
    from ymf.closure import load, plain
    from ymf.symbolic.split import split_problem
    from proteus.Dispatch import dispatch
    from proteus.DispatchRun import RealizeError, weak_penalties

    def parts(name):
        doc, _, _ = load(os.path.join(HERE, name))
        doc = plain(doc)
        return dispatch(doc, "level_set_five"), split_problem(doc, "level_set_five")
    # stated on the condition, no hint: the default (100) is not what the condition says
    found, split = parts("dambreak_short_weak.ymf")
    assert found.models[0].coefficients["eb_penalty_constant"] == 100.0
    assert [c["penalty"] for c in _flow_velocity_conditions(split, "weak")] == [1.0e6]
    assert weak_penalties(split, found) == {"flow": 1.0e6}
    # the hint of dambreak.ymf (1e6) and a condition that states the same number agree; another does not
    found, split = parts("dambreak_short.ymf")
    assert found.models[0].sources["eb_penalty_constant"] == "hint"
    (velocity,) = _flow_velocity_conditions(split)
    assert weak_penalties(split, found) == {}                               # strong: nothing states a penalty
    velocity.update(kind="weak")
    assert weak_penalties(split, found) == {}                               # weak without a penalty: the app's own
    velocity.update(penalty=1.0e6)
    assert weak_penalties(split, found) == {"flow": 1.0e6}
    velocity.update(penalty=10.0)
    with pytest.raises(RealizeError, match=r"flow: the condition on v .* states penalty 10, and the proteus: hint of "
                                           r"flow sets eb_penalty_constant 1e\+06"):
        weak_penalties(split, found)
    # two weak velocity conditions with different penalties, a penalty that is not positive, and a form the app lacks
    velocity.update(penalty=1.0e6)
    second = dict(velocity, penalty=2.0e6, region="elsewhere")
    split["subproblems"][0]["boundary_conditions"].append(second)
    with pytest.raises(RealizeError, match=r"states penalty 2e\+06, and another weak velocity condition of flow states "
                                           r"1e\+06"):
        weak_penalties(split, found)
    second.update(penalty=1.0e6, form="nonsymmetric")
    with pytest.raises(RealizeError, match="in the nonsymmetric form: .*imposes its velocity data in the symmetric"):
        weak_penalties(split, found)
    second.update(form="symmetric", penalty=-1.0)
    with pytest.raises(RealizeError, match="states penalty -1: a positive constant"):
        weak_penalties(split, found)
    # weak on what the setters own (the level set's inflow, the velocity's natural condition) is refused by name
    for variable, kind in (("χ", "dirichlet"), ("v", "neumann")):
        found, split = parts("dambreak_short.ymf")
        owned = next(c for sub in split["subproblems"] for c in sub["boundary_conditions"]
                     if c["variable"] == variable and c["type"] == kind)
        owned.update(kind="weak")
        with pytest.raises(RealizeError, match=r"the condition on %s \(%s on .*\) is imposed weakly" % (variable, kind)):
            weak_penalties(split, found)


def test_the_weak_penalty_is_the_one_the_run_uses(tmp_path):
    """The deck's eb_penalty_constant 1e6 (the case damBreakLevelSet_weak_penalty) against 1e3 on the same condition:
    the answer moves (the penalty reaches the kernel), and the archive says where the constant came from."""
    runs = {}
    for penalty in ("1.0e6", "1.0e3"):
        folder = tmp_path / penalty
        folder.mkdir()
        for name in os.listdir(HERE):
            if name.endswith(".ymf"):
                shutil.copy(os.path.join(HERE, name), str(folder / name))
        text = (folder / "dambreak_short_weak.ymf").read_text()
        (folder / "dambreak_short_weak.ymf").write_text(text.replace("penalty: 1.0e6", "penalty: " + penalty))
        ran = _run([sys.executable, "-m", "proteus.cli", "run", str(folder / "dambreak_short_weak.ymf"),
                    "--outdir", str(folder)], folder, 1)
        assert ran.returncode == 0, ran.stdout[-3000:] + ran.stderr[-3000:]
        (archive,) = [f for f in os.listdir(str(folder)) if f.endswith(".h5")]
        runs[penalty] = _arrays(folder / archive, archive[:-3])["velocity_t4"]
        (record,) = [f for f in os.listdir(str(folder)) if f.endswith(".archive.ymf")]
        assert "eb_penalty_constant: weak velocity condition" in (folder / record).read_text()
    assert float(numpy.abs(runs["1.0e6"] - runs["1.0e3"]).max()) > 1e-3          # measured 9.9e-3 of a max 0.74


def test_a_weakly_imposed_state_is_refused_by_name_where_the_app_imposes_it_strongly():
    from ymf.closure import load, plain
    from ymf.symbolic.split import split_problem
    from proteus.Dispatch import dispatch
    from proteus.DispatchRun import RealizeError, precheck
    # two-phase: the tank's setters decide how a face is imposed (ymf's split gives each condition its `kind`)
    doc, _, _ = load(os.path.join(HERE, "dambreak_short.ymf"))
    doc = plain(doc)
    found, split = dispatch(doc, "level_set_five"), split_problem(doc, "level_set_five")
    precheck(doc, found, split, 1)
    pressure = next(c for sub in split["subproblems"] for c in sub["boundary_conditions"] if c["variable"] == "p")
    pressure.update(kind="weak", penalty=10.0)
    with pytest.raises(RealizeError, match=r"flow: the condition on p \(dirichlet on .*\) is imposed weakly .*penalty 10"):
        precheck(doc, found, split, 1)
    # shallow water: states are imposed at the boundary nodes (test_what_the_realizer_cannot_impose_on_a_shallow_water_boundary_is_refused: "SWFlow imposes a state strongly")
