"""C5 close-out (wave "closeout", row A2): what dispatch and ``pro run`` take of a boundary, and what they refuse by name.

(a) a state on part of a two-phase tank side, (b) ``only`` / ``trace`` in one system, (c) ``trace`` in an ADR problem,
(d) every weak boundary kind of the apps dispatched or refused by name, (e) the ``ymf`` comment of ``sdist.yml``,
(f) ``advecting_velocity`` (the last section).
"""
import copy
import os
import re
import shutil
import subprocess
import sys

import numpy
import pytest

pytest.importorskip("ymf")

h5py = pytest.importorskip("h5py")
strictyaml = pytest.importorskip("strictyaml")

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
    return subprocess.run(command, cwd=str(cwd), capture_output=True, text=True, timeout=900, env=env)


def _arrays(path):
    """{dataset: array} of an archive (the solution and mesh arrays; text datasets are left out)."""
    out = {}
    with h5py.File(str(path), "r") as f:
        def visit(key, item):
            if isinstance(item, h5py.Dataset):
                value = item[()]
                if isinstance(value, numpy.ndarray) and value.dtype.kind in "iuf":
                    out[key] = value
        f.visititems(visit)
    return out


def _split_of(name, entry, mutate=None):
    from ymf.closure import load, plain
    from ymf.symbolic.split import split_problem
    doc, _, _ = load(os.path.join(HERE, name))
    doc = plain(doc)
    if mutate:
        mutate(doc)
    return split_problem(doc, entry)


def _stored_split(tmp_path):
    """ymf's split of the stored-mesh dam break (MESH_PREFIX replaced), for the realizer's data-only parts."""
    from ymf.closure import load, plain
    from ymf.symbolic.split import split_problem
    for name in os.listdir(HERE):
        if name.endswith(".ymf"):
            shutil.copy(os.path.join(HERE, name), str(tmp_path / name))
    spec = tmp_path / "dambreak_short_stored.ymf"
    spec.write_text(spec.read_text().replace("MESH_PREFIX", os.path.join(DECKS, "meshDambreak")))
    doc, _, _ = load(str(spec))
    return None, split_problem(plain(doc), ENTRY)


def _boundary_of(conditions, split):
    """shallow_water_boundary of the transcritical bump's split with its boundary conditions replaced."""
    from proteus.DispatchRun import shallow_water_boundary
    split = copy.deepcopy(split)
    split["subproblems"][0]["boundary_conditions"] = conditions
    return shallow_water_boundary(split)


PARTIAL = "dambreak_short_partial_top.ymf"
ENTRY = "level_set_five"


def _tank_of(split, tmp_path, he=0.2576):
    from proteus import Comm
    from proteus.DispatchRun import _tank
    return _tank(split, he, "partial", str(tmp_path), Comm.get())


# ---- (a) a state on part of a two-phase tank side ------------------------------------------------------------

def test_a_state_on_part_of_a_tank_side_cuts_the_side_where_the_conditions_change():
    from proteus.DispatchRun import tank_sides
    sides = tank_sides(_split_of(PARTIAL, ENTRY))
    assert sorted(sides) == ["x+", "x-", "y+", "y+#1", "y-"]
    assert sides["y+"][:2] == ("walls", "setFreeSlip") and sides["y+#1"][:2] == ("top", "setAtmosphere")
    assert sides.cuts == {"y+": [1.0]}                       # at 1.0, not 0.9999999999999999: the cut is tidied
    assert sides.extent == {"y+": (0.0, 1.0), "y+#1": (1.0, 3.22)}
    assert all(sides[s][:2] == ("walls", "setFreeSlip") for s in ("x+", "x-", "y-"))


def test_a_part_stated_on_a_condition_cuts_the_side_the_same_way():
    """The part is the condition's, the region the whole top: the same two stretches as when the regions are."""
    from proteus.DispatchRun import tank_sides

    def by_part(doc):
        strong = doc["model"]["strong_form"]
        strong["boundary_regions"] = [
            {"name": "walls", "where": "x = 0 or x = 3.22 or y = 0"}, {"name": "top", "where": "y = 1.8"}]
        strong["boundary_sets"] = [{"region": "walls", "set": "free_slip"}, {"region": "top", "set": "atmosphere"}]
    split = _split_of("dambreak_short.ymf", ENTRY, by_part)
    whole = tank_sides(split)
    assert sorted(whole) == ["x+", "x-", "y+", "y-"]          # the whole top is the atmosphere
    changed = copy.deepcopy(split)
    for sub in changed["subproblems"]:
        for c in sub.get("boundary_conditions") or []:
            if c["region"] == "top":
                c["part"] = "x >= 1.0"
    # the part leaves x < 1.0 of the top with no condition: refused by its stretch, not cut into a side nothing holds on
    from proteus.DispatchRun import RealizeError
    with pytest.raises(RealizeError, match=r"side y\+ from 0 to 1 of the tank is in no boundary region"):
        tank_sides(changed)


def test_the_cut_tank_has_a_boundary_tag_and_a_setter_for_each_stretch(tmp_path):
    domain, record = _tank_of(_split_of(PARTIAL, ENTRY), tmp_path)
    vertices = numpy.array(domain.vertices)
    assert any(numpy.allclose(v, [1.0, 1.8]) for v in vertices)
    flags = {}                                      # the tag of the segment between each pair of points on the top
    for (a, b), flag in zip(domain.segments, domain.segmentFlags):
        pa, pb = vertices[a], vertices[b]
        if pa[1] == pb[1] == 1.8:
            flags[(min(pa[0], pb[0]), max(pa[0], pb[0]))] = int(flag)
    assert sorted(flags) == [(0.0, 1.0), (1.0, 3.22)] and len(set(flags.values())) == 2
    types = {span: domain.BCbyFlag[flag].BC_type for span, flag in flags.items()}
    assert types == {(0.0, 1.0): "FreeSlip", (1.0, 3.22): "Atmosphere"}
    assert record["y+#1"]["extent"] == [1.0, 3.22] and record["y+#1"]["setter"] == "setAtmosphere"
    # the new stretch has the orientation of its side (outward normal +y): setAtmosphere sets the diffusive flux of the
    # normal's component v, and not u's
    open_top = domain.BCbyFlag[flags[(1.0, 3.22)]]
    assert open_top.v_diffusive.uOfXT is not None and open_top.u_diffusive.uOfXT is None


def test_a_part_of_a_face_of_a_3d_tank_is_refused_by_name():
    from proteus.DispatchRun import RealizeError, tank_sides

    def top_part(doc):
        strong = doc["model"]["strong_form"]
        strong["boundary_regions"][0]["where"] = "x = 0 or x = 3.22 or y = 0 or y = 1 or z = 0"
        strong["boundary_regions"][1]["where"] = "z = 1.8 and x >= 1.0"
    with pytest.raises(RealizeError, match="side z\\+ of the tank is in .*part of a face of a 3-D tank is not realized"):
        tank_sides(_split_of("dambreak3d_short.ymf", ENTRY, top_part))


def test_a_part_of_a_stored_meshs_side_is_refused_by_name(tmp_path):
    """A stored mesh has the tags it was made with, one per side of the tank: it cannot be cut."""
    from proteus.DispatchRun import RealizeError, tank_sides
    _, split = _stored_split(tmp_path)
    split = copy.deepcopy(split)
    tops = [c for sub in split["subproblems"] for c in sub.get("boundary_conditions") or [] if c["region"] == "top"]
    assert tops
    for c in tops:
        c["part"] = "x >= 1.0"
    with pytest.raises(RealizeError, match=r"\(part: 'x >= 1.0'\): a region named by mesh tags is a stored mesh's"):
        tank_sides(split)


def _run_partial(folder, ranks):
    folder.mkdir()
    for name in os.listdir(HERE):
        if name.endswith(".ymf"):
            (folder / name).write_text(open(os.path.join(HERE, name)).read())
    ran = _run([sys.executable, "-m", "proteus.cli", "run", str(folder / PARTIAL), "--outdir", str(folder)],
               folder, ranks)
    assert ran.returncode == 0, ran.stdout[-3000:] + ran.stderr[-3000:]
    (archive,) = [f for f in os.listdir(str(folder)) if f.endswith(".h5")]
    (record,) = [f for f in os.listdir(str(folder)) if f.endswith(".archive.ymf")]
    return _arrays(folder / archive), (folder / record).read_text()


@pytest.mark.skipif(MPIEXEC is None, reason="mpiexec not available")
def test_a_state_on_part_of_the_top_runs_on_one_and_two_ranks_alike(tmp_path):
    serial, record = _run_partial(tmp_path / "one", 1)
    parallel, _ = _run_partial(tmp_path / "two", 2)
    assert "y+#1" in record and "extent" in record            # the run's record says the top was cut
    assert float(numpy.abs(serial["velocity_t4"]).max()) > 0.1             # the water moved
    for found in (serial, parallel):
        # the two stretches of the top are the mesh's two boundary tags: 3 (the tank's y+) left of the cut, 6 right of it
        x, y = found["nodesSpatial_Domain0"][:, 0], found["nodesSpatial_Domain0"][:, 1]
        types = found["nodeMaterialTypes_t0"]
        assert set(types[(y == 1.8) & (x < 0.99)]) == {3} and set(types[(y == 1.8) & (x > 1.01) & (x < 3.2)]) == {6}
    both = sorted(set(serial) & set(parallel))                              # (a parallel archive has a cell map more)
    assert {k for k in serial if k not in both} == set() and {k for k in parallel if k not in both} <= {
        "CellMapInputSpatial_Domain0"}
    assert numpy.array_equal(serial["nodesSpatial_Domain0"], parallel["nodesSpatial_Domain0"])
    for name in both:
        if serial[name].dtype.kind == "f":
            assert numpy.allclose(serial[name], parallel[name], rtol=1e-8, atol=1e-10), (
                name, float(numpy.abs(serial[name] - parallel[name]).max()))


# ---- (b) `only` / `trace` in one system: a refusal naming the word, not a traceback ---------------------------

_WHOLE = '''      - region: "outer"
        variable: v
        type: dirichlet
        formula: "(1 - exp(λx) cos(2πy), λ/(2π) exp(λx) sin(2πy))"
'''


def _outer_velocity(extra):
    """A velocity condition on the whole boundary with ``extra`` words; a trace is the condition's value, so a
    condition with one has no formula."""
    value = "" if "trace" in extra else ', formula: "(1 - exp(λx) cos(2πy), λ/(2π) exp(λx) sin(2πy))"'
    return '      - {region: "outer", variable: v, type: dirichlet, %s%s}\n' % (extra, value)


@pytest.mark.parametrize("word, extra", [
    ("only", "only: inflow"),
    ("trace", "trace: {via: other, at: previous_step}"),
])
def test_a_word_one_system_does_not_run_is_refused_by_name_before_anything_runs(tmp_path, word, extra):
    folder = tmp_path / word
    folder.mkdir()
    base = open(os.path.join(HERE, "kovasznay_vector.ymf"), encoding="utf-8").read()
    assert _WHOLE in base
    spec = folder / (word + ".ymf")
    spec.write_text(base.replace(_WHOLE, _outer_velocity(extra)), encoding="utf-8")
    ran = _run([sys.executable, "-m", "proteus.cli", "run", str(spec), "--discretization", "taylor_hood", "--cells", "8",
                "--outdir", str(folder)], folder, 1)
    assert ran.returncode == 2, ran.stdout[-2000:] + ran.stderr[-2000:]
    assert "Traceback" not in ran.stderr, ran.stderr[-3000:]
    assert "cannot close, so nothing was run" in ran.stderr
    assert word in ran.stderr
    assert not [f for f in os.listdir(str(folder)) if f.endswith(".h5")]       # nothing was solved


# ---- (c) `trace` (and `only`) in an ADR problem -----------------------------------------------------------

def _adr_problem_of_kovasznay():
    from ymf.closure import load, plain
    from ymf.symbolic import adr_problem
    doc, _, _ = load(os.path.join(HERE, "kovasznay_vector.ymf"))
    return adr_problem(plain(doc))


@pytest.mark.parametrize("word, value", [
    ("trace", {"of": "v", "via": "other", "at": "previous_step"}),
    ("only", "inflow"),
])
def test_an_adr_problem_carrying_a_word_its_readers_do_not_take_is_refused_by_name(word, value):
    from proteus.ADRProblem import physics
    problem = _adr_problem_of_kovasznay()
    physics(problem, "kovasznay")                                   # as ymf gives it: builds
    problem = copy.deepcopy(problem)
    problem["dirichlet"][0][word] = value
    with pytest.raises(ValueError, match=r"dirichlet condition on .*\(%s: .*it was not run" % word):
        physics(problem, "kovasznay")


# ---- (d) every weak kind in the apps dispatched or refused by name ----------------------------------------------

def test_a_weak_shallow_water_wall_is_the_schemes_own_flux_and_takes_no_penalty_or_form():
    from proteus.DispatchRun import RealizeError
    split = _split_of("transcritical_bump.ymf", "convex_limited")
    conditions = split["subproblems"][0]["boundary_conditions"]
    wall = {"region": "all", "variable": "q", "type": "neumann", "components": ["q_0", "q_1"], "where": None,
            "value": {"q_0": "0.0", "q_1": "0.0"}}
    state = conditions[1]
    # a wall stated weak is what SWFlow's boundary flux is (dispatched, as the strong wall is)
    boundary = _boundary_of([state, dict(wall, kind="weak")], split)
    assert boundary["name"] == _boundary_of([state, dict(wall, kind="strong")], split)["name"]
    # but a penalty or a form is a Nitsche constant it has no place for
    for word, value in (("penalty", 100.0), ("form", "symmetric")):
        with pytest.raises(RealizeError, match=r"imposed weakly with a stated %s \(%s: .*\): SWFlow's wall and outflow "
                                               r"fluxes have no %s" % (word, word, word)):
            _boundary_of([state, dict(wall, kind="weak", **{word: value})], split)


def test_a_weak_condition_on_a_model_no_family_covers_says_where_it_waits():
    """Richards and TADR models are no family of the dispatch: a weak kind of theirs is refused by name, with the
    place it waits for (the engine plan's ADR family)."""
    from ymf.closure import load, plain
    from proteus.Dispatch import DispatchError, dispatch
    doc, _, _ = load(os.path.join(HERE, "dambreak_short.ymf"))
    doc = plain(doc)
    doc["model"]["physical_model"] = {"processes": ["variably_saturated_flow"], "assumptions": ["richards"]}
    with pytest.raises(DispatchError) as plain_refusal:
        dispatch(doc, ENTRY)
    assert "matches no family" in str(plain_refusal.value) and "imposes weakly" not in str(plain_refusal.value)
    doc["model"]["strong_form"]["boundary_conditions"] = [
        {"region": "top", "variable": "p", "type": "dirichlet", "value": 0.0, "imposed": "weak"}]
    with pytest.raises(DispatchError, match=r"top \(p, dirichlet\).*Richards or a transport \(TADR\).*engine plan"):
        dispatch(doc, ENTRY)


# ---- (e) the sdist.yml comment on ymf -----------------------------------------------------------------------

def test_the_sdist_comment_on_ymf_names_no_version_that_can_go_stale():
    """The workflow's comment said ``ymf >=0.3.1`` while the environment files' floor moved on (0.3.4, 0.3.5, ...):
    it points at the files' ``ymf >=`` entry instead, and says nothing about a number."""
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    text = open(os.path.join(root, ".github", "workflows", "sdist.yml"), encoding="utf-8").read()
    comment = [l for l in text.splitlines() if l.lstrip().startswith("#") and "ymf" in l and "PyPI" in l]
    assert comment, "the comment on where ymf comes from is gone"
    assert not [l for l in comment if re.search(r"ymf\s*>=?\s*[0-9]", l)], comment
    assert "environment files" in " ".join(comment)


# ---- (f) `stabilization.advecting_velocity` (D13b): read, applied where a kernel implements it, refused otherwise ---

def _ymf_has_advecting_velocity():
    from ymf import vocabulary
    return hasattr(vocabulary, "ADVECTING_VELOCITY")


needs_word = pytest.mark.skipif(not _ymf_has_advecting_velocity(),
                                reason="this ymf has no stabilization.advecting_velocity (ymf after 0.3.8)")


def _flow_states(word):
    def mutate(doc):
        entry = next(d for d in doc["solution_paths"]["discretizations"] if d["name"] == ENTRY)
        flow = next(s for s in entry["subproblems"] if s["name"] == "flow")
        flow["stabilization"] = {"method": "ASGS"} if word is None else {"method": "ASGS", "advecting_velocity": word}
    return mutate


def _dispatch_flow(word):
    from ymf.closure import load, plain
    from proteus.Dispatch import dispatch
    doc, _, _ = load(os.path.join(HERE, "dambreak_short.ymf"))
    doc = plain(doc)
    _flow_states(word)(doc)
    return dispatch(doc, ENTRY)


@needs_word
def test_rans2p_takes_the_lagged_divergence_free_advecting_velocity_and_nothing_else():
    from proteus.Dispatch import DispatchError
    flow = next(m for m in _dispatch_flow("lagged_divergence_free") if m.subproblem == "flow")
    assert flow.module == "proteus.kernels.RANS2P" and flow.sources["advecting_velocity"] == "spec"
    assert "advecting_velocity" not in next(m for m in _dispatch_flow(None) if m.subproblem == "flow").sources
    for word in ("current", "lagged"):
        with pytest.raises(DispatchError, match=r"flow: stabilization.advecting_velocity is %s, and rans2p_nonconservative "
                                                r"\(RANS2P\) implements lagged_divergence_free" % word):
            _dispatch_flow(word)


@needs_word
def test_the_adr_systems_velocity_pressure_supg_takes_current_and_refuses_the_lagged_words():
    from ymf.closure import load, plain
    from proteus.cli.ymfrun import blockers
    from ymf.symbolic import adr_problem
    doc, _, _ = load(os.path.join(HERE, "kovasznay_vector.ymf"))
    doc = plain(doc)
    problem = adr_problem(doc)
    entry = next(d for d in doc["solution_paths"]["discretizations"] if d["name"] == "taylor_hood")
    entry["stabilization"] = {"method": "ASGS", "advecting_velocity": "current"}
    assert not [b for b in blockers(doc, problem, entry) if "advecting_velocity" in b]
    for word in ("lagged", "lagged_divergence_free"):
        entry["stabilization"] = {"method": "ASGS", "advecting_velocity": word}
        (reason,) = blockers(doc, problem, entry)
        assert "stabilization.advecting_velocity is %s" % word in reason and "implements current" in reason
