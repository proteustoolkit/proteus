"""
Classes for archiving numerical solution data

.. inheritance-diagram:: proteus.Archiver
   :parts: 1
"""
from . import Profiling
from .Profiling import logEvent
from . import Comm
import numpy
import os
import h5py

memory = Profiling.memory

#: The dtype of the index arrays the XDMF writers number themselves -- the
#: point numbering of quadrature, DG and particle meshes -- as opposed to a
#: mesh's own connectivity, whose dtype comes from the mesh. The writers
#: build those arrays with it and declare them with it, so the two cannot
#: disagree. It is the mesh index type, proteus_index_t.
from .cmeshTools import INDEX_DTYPE as GENERATED_INDEX_DTYPE

def xdmf_number_type(*arrays):
    """``{"DataType": ..., "Precision": ...}`` for a DataItem holding ``arrays``.

    Pass the array a DataItem describes, or its dtype. Pass several when the
    data is computed from them, as in ``offset + l2g``: the type is the one
    numpy gives that expression (``numpy.result_type``). The XDMF writers
    build a DataItem at every step but write its data only when the mesh
    changes, so they name what the data is made from, which always exists.

    The map from dtype to XDMF type is :func:`ymf.archive.data_item_for`'s,
    so the XDMF writers and the ymf writers cannot describe one array two
    ways, and a dtype with no XDMF type is refused rather than guessed.
    Before this, the mesh writers declared ``Int`` (4 bytes) and
    ``Float``/``8`` whatever they wrote.
    """
    from ymf.archive import data_item_for
    item = data_item_for(numpy.empty(0, numpy.result_type(*arrays)), inline=True)
    return {"DataType": item["data_type"], "Precision": str(item["precision"])}


class ArchiveCollection(object):
    """One temporal collection of the running archive.

    A collection is one finite-element space's sequence of grids, one per
    archived instant, and it holds only the *current* step's grid: the
    writers build it, :meth:`AR_base.sync` stores it in the HDF5 file and
    clears it, so the running document is never more than one step deep.
    The grid is a ymf grid dict (``topology``, ``geometry``, ``attributes``
    and an optional ``name``), built by :meth:`AR_base.write_grid`,
    :meth:`AR_base.write_topology`, :meth:`AR_base.write_geometry` and
    :meth:`AR_base.write_field`, and stored as it is.

    Before the XDMF retirement this was a ``<Grid GridType="Collection"
    CollectionType="Temporal">`` element whose last child was the current
    step; the writers compared that child's ``<Time>`` with the time being
    written to decide whether to start a new grid. :meth:`is_current` is
    that test.
    """
    def __init__(self, name):
        self.name = name
        self.grid = None
        self.time = None
        self.tCount = None

    def new_grid(self, t, tCount, name=None):
        """Start the grid of a new step at time ``t``. Returns it."""
        grid = {}
        if name is not None:
            grid["name"] = name
        grid["topology"] = None
        grid["geometry"] = None
        grid["attributes"] = []
        self.grid, self.time, self.tCount = grid, float(t), tCount
        return grid

    def is_current(self, t):
        """Whether the grid held is the one for time ``t``.

        False after :meth:`clear`, so the first writer of a step builds
        the grid and the others at the same time attach fields to it.
        """
        return self.grid is not None and self.time == float(t)

    def clear(self):
        """Drop the stored step's grid; the next writer starts a new one."""
        self.grid = None


class ArchiveDomain(object):
    """The running archive's temporal collections, in the order created.

    What the writers used to reach as ``ar.domain``, the ``<Domain>``
    element of the in-memory XDMF tree. Collections are found by name
    (:meth:`collection`) or by position (``domain[0]``, as
    ``MeshTools.Mesh.writeMeshXdmf`` does for the base mesh and its
    element-boundary mesh), and are never removed: the order they were
    created in is the order the archive records them.
    """
    def __init__(self):
        self.collections = []

    def __iter__(self):
        return iter(self.collections)

    def __len__(self):
        return len(self.collections)

    def __getitem__(self, index):
        return self.collections[index]

    def names(self):
        return [c.name for c in self.collections]

    def get(self, name):
        """The collection called ``name``, or None."""
        for c in self.collections:
            if c.name == name:
                return c
        return None

    def collection(self, name, create=True):
        """The collection called ``name``, created at the end if missing.

        With ``create=False`` a missing collection is None rather than
        made: a writer continuing a run (``init=False``) expects its
        collection to exist.
        """
        c = self.get(name)
        if c is None and create:
            c = ArchiveCollection(name)
            self.collections.append(c)
        return c

    def clear_step(self):
        for c in self.collections:
            c.clear()

class ArchiveFlags(object):
    EVERY_MODEL_STEP     = 0
    EVERY_USER_STEP      = 1
    EVERY_SEQUENCE_STEP  = 2
    UNDEFINED            =-1
#
class AR_base(object):
    """An archive: field data in ``<filename>.h5``, a ymf document beside it.

    Proteus writes no ``.xmf``. Each step's grid metadata is stored in the
    HDF5 file (:meth:`allGatherIncremental`), and :meth:`close` assembles
    ``<filename>.ymf`` from it. For ParaView or VisIt, ``ymf2xmf
    <filename>.ymf`` derives an ``.xmf`` that references the same HDF5
    datasets; ``gatherTimes`` rebuilds both from the ``.h5`` alone.

    ``self.domain`` is the running document: an :class:`ArchiveDomain` of
    named collections, each holding the ymf grid dict of the current step.
    The writers build those dicts through :meth:`write_grid`,
    :meth:`write_topology`, :meth:`write_geometry` and :meth:`write_field`,
    and :meth:`allGatherIncremental` stores them. Nothing in proteus builds
    or parses XML any more: ``ymf2xmf`` derives XDMF from the ``.ymf``, and
    the one XDMF proteus still reads -- the ``.xmf`` beside a <= 1.9.x
    archive, for the order of its collections -- goes through ``ymf.xdmf``.

    ``useGlobalXMF`` and ``gatherAtClose`` are accepted and ignored. They
    chose between one ``.xmf`` and one per rank, gathered at close; the
    HDF5 metadata makes that choice for a reader, and ``global_sync`` is
    what decides the layout of the data.

    **Modes.** One writer, with switches; a ``mode`` names a combination
    of them (:data:`MODES`), and a switch given explicitly overrides what
    the mode says:

    ``incremental``
        append each step to the ``.ymf`` as it is archived (the default),
        or write the ``.ymf`` only at close, from the HDF5 metadata.
    ``driver``
        how the ``.h5`` is used: ``"mpio"`` (the default), every rank
        writing its part of one file through parallel HDF5; ``"serial"``,
        one file that master alone opens and writes, the other ranks
        sending it their arrays (no parallel HDF5 needed, the same file,
        at the cost of the gather; such an archive cannot be hot started
        on several ranks); or ``"per-rank"``, every rank writing its own
        ``<filename>_p<rank>.h5`` with plain HDF5 and no communication at
        all. Per-rank files hold per-rank datasets, so this driver sets
        ``global_sync`` off.
    ``document``
        with per-rank files, where the grids are described: ``"global"``
        (the default), one ``<filename>.ymf`` whose every step is a spatial
        collection of the ranks' grids, each referencing its rank's file
        (the roster's layout B: one thing to open, built by master from
        the gathered grids); or ``"per-rank"``, one ``<filename>_p<rank>.ymf``
        per rank, each step a single grid, each rank writing its own with
        no collective step and no single point of failure (layout C). The
        single-file drivers take ``"global"`` only.
    ``includeLog``
        carry the run's log, and proteus's version and command line,
        in the ``.ymf`` under ``extra: proteus``.
    ``inline``
        no ``.h5`` at all: the arrays are copied into the ``.ymf``
        (``values`` on every data item), which is then self-contained.
        For problems small enough to want that.

    ======================  ===========  ======  ========  ==========  ======
    mode                    incremental  driver  document  includeLog  inline
    ======================  ===========  ======  ========  ==========  ======
    ``"without-a-net"``     off          mpio    global    off         off
    ``"split"`` (default)   on           mpio    global    off         off
    ``"kitchen-sink"``      on           mpio    global    on          off
    ``"ymf-only"``          on           --      global    off         on
    ======================  ===========  ======  ========  ==========  ======

    *Without a net* is the ``.h5`` alone during the run, the ``.ymf``
    derived from it at close -- and derivable again by ``gatherTimes``,
    which is the net. *Split* is the ``.h5`` plus a ``.ymf`` that is
    current at every step; the problem's own ``.ymf`` specification, the
    third file of that mode, is the ``pro`` command's. *Kitchen sink* adds
    the log and the run's provenance to the document. *Ymf only* is one
    file. The driver and document switches combine with any mode:
    ``driver="per-rank"`` with ``document="global"`` or ``"per-rank"`` are
    the two per-rank-file layouts, and ``driver="serial"`` the one for a
    build without parallel HDF5.
    """
    #: Names for combinations of the switches; see the class docstring.
    MODES = {
        "without-a-net": {"incremental": False},
        "split":         {},
        "kitchen-sink":  {"includeLog": True},
        "ymf-only":      {"inline": True},
    }
    #: The HDF5 drivers an archive can be opened with.
    DRIVERS = ("mpio", "serial", "per-rank")
    #: Where the grids of per-rank files are described.
    DOCUMENTS = ("global", "per-rank")
    #: HDF5 root attribute recording the document layout (:data:`DOCUMENTS`), so
    #: a reader of a per-rank file knows whether its steps are single grids.
    DOCUMENT_ATTR = "ymf_archive_document"

    def __init__(self,dataDir,filename,
                 useTextArchive=False,
                 gatherAtClose=True,
                 useGlobalXMF=True,
                 hotStart=False,
                 readOnly=False,
                 global_sync=True,
                 mode=None,
                 incremental=None,
                 driver=None,
                 document=None,
                 includeLog=None,
                 inline=None):
        comm=Comm.get()
        self.comm=comm
        self.rank = comm.rank()
        self.size = comm.size()
        self.dataDir=dataDir
        self.filename=filename
        self.readOnly = readOnly
        self.n_datasets = 0
        self.archived_domain = None
        #the running document: appended to a step at a time, never rewritten
        self._liveYmfStarted = False
        self._liveYmfWarned = False
        self.global_sync = global_sync
        switches = self.resolve_mode(mode, incremental=incremental, driver=driver,
                                     document=document, includeLog=includeLog,
                                     inline=inline)
        self.mode = switches["mode"]
        self.writeIncrementalYmf = switches["incremental"]
        self.driver = switches["driver"]
        self.document = switches["document"]
        self.includeLog = switches["includeLog"]
        self.inline = switches["inline"]
        #the arrays of an inline archive, by dataset name, on master; and
        #the document they are copied into, a step at a time
        self._inlineArrays = {}
        self._inlineDomain = None
        #the step each mesh array was last written at, and the mesh epoch it
        #was written for, by dataset name without the step (mesh_step)
        self._meshSteps = {}
        #(name at this step, name of the dataset it refers to) for the mesh arrays a step reuses
        #(_aliasEarlierStep); made soft links in the file at sync (_writeAliases)
        self._meshAliases = []
        self._gridStep = None
        comm_world = self.comm.comm.tompi4py()
        self.domain = ArchiveDomain()
        if self.inline and (hotStart or readOnly):
            raise ValueError("an inline (ymf-only) archive has no .h5 to hot start from or read")
        if self.driver == "serial" and self.size > 1 and (hotStart or readOnly):
            raise ValueError(
                "a serial-driver archive is written by master alone, so the other "
                "ranks cannot read it: hot start or read it with the mpio driver")
        if self.driver == "per-rank" and self.global_sync:
            #a global array cannot span files: per-rank files hold per-rank
            #datasets, which is what global_sync off means
            logEvent("Archive %s: per-rank files hold per-rank datasets; "
                     "global_sync is off" % (filename,), level=2)
            self.global_sync = False
        if self.inline:
            #no file: the "reference" every data item carries is the dataset
            #name, which allGatherIncremental replaces with the values
            self.hdfFilename=filename+".h5"
            self.hdfFile=None
            self.dataItemFormat="XML"
        elif not useTextArchive:
            if hotStart:
                mode = "a"
            elif readOnly:
                mode = "r"
            else:
                mode = "w"
            if self.driver == "per-rank":
                self.hdfFilename = "%s_p%d.h5" % (filename, self.rank)
            else:
                self.hdfFilename=filename+".h5"
            path = os.path.join(self.dataDir,self.hdfFilename)
            if self.driver == "mpio":
                self.hdfFile=h5py.File(path, mode, driver="mpio", comm = comm_world)
            elif self.driver == "per-rank" or self.comm.isMaster():
                self.hdfFile=h5py.File(path, mode)
            else:
                self.hdfFile=None
            self.dataItemFormat="HDF"
            if mode == "w":
                self.comm.barrier()
        else:
            self.textDataDir=filename+"_Data"
            if readOnly:
                assert(os.path.exists(self.textDataDir))
            elif not os.path.exists(self.textDataDir):
                try:
                    os.mkdir(self.textDataDir)
                except:
                    self.textDataDir=""
            self.hdfFile=None
            self.dataItemFormat="XML"
        if hotStart and self.hdfFile is not None:
            self._seed_domain()

    @classmethod
    def resolve_mode(cls, mode=None, **switches):
        """The switch values a ``mode`` and explicit switches combine to.

        Returns ``{"mode", "incremental", "driver", "includeLog", "inline"}``.
        A switch passed as something other than None wins over the mode;
        the mode wins over the defaults (``"split"``'s). An unknown mode
        or driver is refused by name.
        """
        if mode is None:
            mode = "split"
        if mode not in cls.MODES:
            raise ValueError("archive mode %r is not one of %s"
                             % (mode, ", ".join(sorted(cls.MODES))))
        resolved = {"incremental": True, "driver": "mpio", "document": "global",
                    "includeLog": False, "inline": False}
        resolved.update(cls.MODES[mode])
        for name, value in switches.items():
            if name not in resolved:
                raise TypeError("unknown archive switch %r" % (name,))
            if value is not None:
                resolved[name] = value
        if resolved["driver"] not in cls.DRIVERS:
            raise ValueError("archive driver %r is not one of %s"
                             % (resolved["driver"], ", ".join(cls.DRIVERS)))
        if resolved["document"] not in cls.DOCUMENTS:
            raise ValueError("archive document %r is not one of %s"
                             % (resolved["document"], ", ".join(cls.DOCUMENTS)))
        if resolved["document"] == "per-rank" and resolved["driver"] != "per-rank":
            raise ValueError(
                "a per-rank document describes a per-rank file: document='per-rank' "
                "needs driver='per-rank', not %r" % (resolved["driver"],))
        if resolved["inline"] and resolved["driver"] != "mpio":
            raise ValueError("an inline (ymf-only) archive has no .h5, so it takes no driver")
        resolved["mode"] = mode
        return resolved

    @property
    def writesDocument(self):
        """Whether this rank writes a ``.ymf``: master, or every rank for per-rank documents."""
        return self.document == "per-rank" or self.comm.isMaster()

    @property
    def uniformSteps(self):
        """Whether a step of this rank's document is one grid (not a spatial collection)."""
        return self.global_sync or self.document == "per-rank"

    def documentPath(self):
        """This rank's ``.ymf``: ``<filename>.ymf``, or ``<filename>_p<rank>.ymf`` per rank."""
        if self.document == "per-rank":
            return os.path.join(self.dataDir, "%s_p%d.ymf" % (self.filename, self.rank))
        return os.path.join(self.dataDir, self.filename + ".ymf")

    @property
    def writesDatasets(self):
        """Whether the writers hand their arrays to the archive as datasets.

        True for every HDF5 driver and for an inline archive (whose
        "datasets" become the values in the document); False only for a
        text archive, which writes sidecar files itself. The writers used
        to test ``ar.hdfFile is not None``, which is wrong on the ranks
        of a serial-driver archive that hold no file.
        """
        return self.dataItemFormat == "HDF" or getattr(self, "inline", False)

    def _document_extra(self, with_log, domain=None):
        """What the ``.ymf`` carries beside the domain: the run's provenance.

        Always proteus's version, the rank count and the mode -- what any
        two runs of the same computation share, so the documents of two
        such runs stay identical. With ``includeLog`` the command line as
        well, and the run's log (``with_log`` chooses, since the log is
        only complete at close).
        """
        import sys
        provenance = {"ranks": self.size, "archive_mode": self.mode,
                      "archive_driver": self.driver}
        if self.document == "per-rank":
            provenance["rank"] = self.rank
        try:
            from proteus import __version__
            provenance["version"] = str(__version__)
        except ImportError:
            pass
        if self.hdfFile is not None:
            hot_starts, _ = self._replacements(domain)
            if hot_starts:
                #a hot start that reaches a time the archive holds replaces that instant: say which
                provenance["hot_starts"] = hot_starts
        if self.includeLog:
            provenance["command"] = " ".join(sys.argv)
        if with_log and self.includeLog:
            logFile = Profiling.logFile
            if logFile is not None and not logFile.closed:
                logFile.flush()
                provenance["log_file"] = os.path.basename(logFile.name)
                try:
                    with open(logFile.name, "r", errors="replace") as f:
                        provenance["log"] = f.read()
                except OSError as error:
                    provenance["log"] = "could not read %s: %s" % (logFile.name, error)
        return {"proteus": provenance}

    def _seed_domain(self):
        """Give a hot-started run the collections its writers append to.

        The writers find their temporal collection by name, or as the
        first one in the domain (``MeshTools.writeMeshXdmf``), so a
        continuing run needs the collections the archive already has, in
        the order they were written, and nothing else: the grids of earlier
        steps are stored by :meth:`sync` and not kept. This used to come
        from parsing the ``.xmf``; the HDF5 file records the names and
        their order itself.
        """
        for name in self._collection_names():
            self.domain.collection(name)
    def _collection_names(self):
        """The archive's temporal-collection names, in the order written.

        A version 2 archive records them in :data:`COLLECTIONS_ATTR`.
        Proteus <= 1.9.x recorded neither the names nor their order, and
        discovering them from the dataset names gives the names but not
        the order, which a hot start needs (``EBMesh`` would sort ahead of
        ``Mesh``). Those archives always came with an ``.xmf``, so the
        order is read from it, and only there.
        """
        raw = self.hdfFile.attrs.get(self.COLLECTIONS_ATTR)
        if raw is not None:
            if isinstance(raw, bytes):
                raw = raw.decode("utf-8")
            return [name for name in raw.split("\n") if name]
        xmf = os.path.join(self.dataDir, self.filename + ".xmf")
        if not os.path.exists(xmf):
            raise IOError(
                "%s was written by proteus <= 1.9.x, which did not record "
                "the order of its time collections; hot starting from it "
                "needs the %s written beside it" % (self.hdfFilename, xmf))
        from ymf.xdmf import collection_names
        return collection_names(xmf)
    #: Bumped when the in-archive metadata layout changes incompatibly.
    #: Written as an attribute on the HDF5 root by
    #: :meth:`allGatherIncremental` and checked by
    #: :meth:`gatherAndWriteTimes`, so reading an archive written by an
    #: incompatible proteus fails with a clear message rather than a
    #: parse error deep inside the reader.
    METADATA_FORMAT_VERSION = 2
    #: HDF5 root attribute holding :data:`METADATA_FORMAT_VERSION`.
    METADATA_VERSION_ATTR = "ymf_archive_metadata_version"
    #: HDF5 root attribute holding the time-collection names, newline
    #: separated, in the order they were written.
    COLLECTIONS_ATTR = "ymf_archive_collections"
    #: HDF5 root attribute recording whether the archive was written as
    #: global arrays (1) or one grid per subdomain (0). Recorded so a
    #: reader need not be told: at one rank the two layouts produce
    #: metadata of the same shape but different XDMF, so it cannot be
    #: inferred from the data.
    GLOBAL_SYNC_ATTR = "ymf_archive_global_sync"

    def _metadata_version(self):
        """Which metadata layout this archive uses.

        Version 1 is XDMF ``<Grid>`` fragments, written by proteus up to
        and including 1.9.x. Version 2 is YAML describing a ymf grid dict.
        Both live in datasets named ``<collection>_<step>``, and a version 1
        archive carries no version attribute at all -- its absence is the
        marker.

        Version 1 is **read**, not refused: an existing XDMF archive must
        stay hot-startable and stay usable with the scripts. Only version 2
        is written.
        """
        found = self.hdfFile.attrs.get(self.METADATA_VERSION_ATTR)
        if found is None:
            return 1
        version = int(found)
        if version > self.METADATA_FORMAT_VERSION:
            raise ValueError(
                "%s holds grid metadata in format version %d; this proteus "
                "reads up to version %d"
                % (self.hdfFilename, version, self.METADATA_FORMAT_VERSION))
        return version

    def _check_metadata_version(self):
        """Kept for callers that only want the refusal on a future version."""
        self._metadata_version()

    def _discover_metadata_datasets(self):
        """Group the metadata datasets by collection, ordered by step.

        Needed for a version 1 archive, which records no collection names.
        Rather than pattern-matching names -- a collection name can itself
        contain underscores and digits, as Mesh_c0p2_Lagrange does -- a
        candidate is confirmed by what it *is*: a one-dimensional array of
        byte strings. Field data is numeric, so nothing else in the file
        looks like this.

        Returns ``{collection_name: [dataset_name_by_step, ...]}``.
        """
        import re

        pattern = re.compile(r"^(.+)_(\d+)$")
        found = {}
        for key, value in self.hdfFile.items():
            if getattr(value, "ndim", None) != 1 or value.dtype.kind != "S":
                continue
            match = pattern.match(key)
            if match is None:
                continue
            found.setdefault(match.group(1), []).append(
                (int(match.group(2)), key))
        return {name: [key for _, key in sorted(steps)]
                for name, steps in found.items()}

    @property
    def archived_times(self):
        """The times recorded in the archive, in the order written.

        Reads the assembled ymf domain rather than the in-memory XML tree.
        Before Phase 2 of the YMF campaign, ``gatherAndWriteTimes`` filled
        ``self.treeGlobal`` from the HDF5 metadata and callers counted
        ``<Time>`` elements in it; the domain dict is the representation
        now, and that tree is gone.

        Empty until :meth:`gatherAndWriteTimes` has run, i.e. until the
        archive is closed.
        """
        domain = self.load_archived_domain() if self.hdfFile is not None \
            else getattr(self, "archived_domain", None)
        if domain is None:
            return []
        if "times" in domain:
            return [instant["time"] for instant in domain["times"]]
        times = []
        for collection in archive_collections(domain):
            for step in collection["data"]:
                times.append(step["time"])
            #every collection covers the same instants, so one is enough
            break
        return times

    def assemble_domain(self, n_steps=None):
        """Build the ymf domain for the whole archive from the HDF5 metadata.

        Used by both ends of the archive's life: :meth:`gatherAndWriteTimes`
        calls it at close to produce the document it writes, and readers
        call it to get the archive's structure without walking XML. That
        shared use is the point -- there is one definition of what the
        archive contains, rather than a writer's idea and a reader's idea
        that can drift.

        ``n_steps`` bounds the search when the caller knows it (the writer
        does, from ``self.n_datasets``). A reader does not, so it is
        discovered: steps are written consecutively from 0, so counting up
        until a step is missing finds them all.

        Returns ``None`` when there is no HDF5 metadata to assemble from,
        which is the text-archive case.
        """
        from ymf.archive import (add_spatial_step, add_uniform_step,
                                 load_grid, new_domain)

        if self.hdfFile is None:
            return None
        version = self._metadata_version()

        raw = self.hdfFile.attrs.get(self.COLLECTIONS_ATTR)
        if raw is not None:
            if isinstance(raw, bytes):
                raw = raw.decode("utf-8")
            collection_names = [name for name in raw.split("\n") if name]
            datasets = {name: None for name in collection_names}
        else:
            #A version 1 archive records no names; find them from the file.
            datasets = self._discover_metadata_datasets()
            collection_names = sorted(datasets)

        #Prefer the mode the archive recorded. A version 2 reader has no way
        #to infer it: at one rank a global write and a per-subdomain write
        #both leave metadata of shape (1,), but the first means a uniform
        #step and the second a spatial collection holding one grid. Version 1
        #records nothing, so there it *is* inferred -- see _v1_grids.
        recorded = self.hdfFile.attrs.get(self.GLOBAL_SYNC_ATTR)
        global_sync = self.global_sync if recorded is None else bool(int(recorded))
        #a per-rank document's steps are single grids whatever the dataset
        #layout: its file describes one subdomain
        document = self.hdfFile.attrs.get(self.DOCUMENT_ATTR)
        if isinstance(document, bytes):
            document = document.decode("utf-8")
        if document == "per-rank":
            global_sync = True

        #Time outside, space inside: walk the steps outermost, and let each
        #collection's grid join the instant at its time (add_*_step with a
        #collection name does that). A collection that is missing a step --
        #one first archived late -- is simply absent from that instant.
        domain = new_domain()
        live = {name: True for name in collection_names}
        seen = set()
        step = 0
        while n_steps is None or step < n_steps:
            found = False
            for collection_name in collection_names:
                if not live[collection_name]:
                    continue
                keys = datasets.get(collection_name)
                if keys is not None:
                    if step >= len(keys):
                        live[collection_name] = False
                        continue
                    dataset_name = keys[step]
                else:
                    dataset_name = self._metadata_dataset_name(
                        collection_name, step)
                    if dataset_name not in self.hdfFile:
                        #Discovering the end of a collection that has had steps
                        #ends it; one that has not had any yet is waiting for
                        #its first (a space first archived late).
                        if n_steps is None and collection_name in seen:
                            live[collection_name] = False
                        continue       # writer knows the count; tolerate a gap
                found = True
                seen.add(collection_name)
                grid_array = self.hdfFile[dataset_name]
                if version == 1:
                    t, grids, step_is_global = self._v1_grids(grid_array)
                else:
                    t = float(grid_array.attrs['Time'])
                    grids = [load_grid(grid_array[j].decode("utf-8"))
                             for j in range(grid_array.shape[0])]
                    step_is_global = global_sync
                if step_is_global:
                    #one already-global grid: its pieces are the archive
                    g = grids[0]
                    space = add_uniform_step(domain, t, g["topology"], g["geometry"],
                                             g.get("attributes", []),
                                             collection=collection_name)
                    #a mesh's own keys (its tagged facets, its provenance with
                    #the mesh fingerprint) travel with it
                    space.update((k, g[k]) for k in ("facets", "provenance") if k in g)
                else:
                    #one grid per rank, presented as a single instant
                    add_spatial_step(domain, t, grids,
                                     collection=collection_name)
            if n_steps is None and not found:
                break
            step += 1
        return domain if collection_names else None

    def _v1_grids(self, grid_array):
        """Read one step out of a version 1 (XDMF fragment) archive.

        Returns ``(time, grids, global_sync)``. Both the time and the
        layout are recovered from the fragments themselves, because
        proteus <= 1.9.x recorded neither reliably:

        * The dataset's ``Time`` attribute was set only on the
          per-subdomain path, so for a global archive the time has to come
          from the ``<Time>`` element inside the fragment.
        * That same asymmetry identifies the layout. The per-subdomain
          writer moved ``<Time>`` out of each grid before storing it, so a
          fragment that still has one was written globally. Shape alone is
          not enough -- both layouts give shape (1,) at a single rank.
        """
        from ymf.xdmf import read_grid_fragment

        parsed = [read_grid_fragment(grid_array[j])
                  for j in range(grid_array.shape[0])]
        grids = [grid for grid, _ in parsed]
        first_time = parsed[0][1]
        global_sync = first_time is not None
        if first_time is not None:
            t = first_time
        else:
            t = float(grid_array.attrs["Time"])
        return t, grids, global_sync

    def load_archived_domain(self):
        """The archive's domain, assembling it from HDF5 on first use.

        For readers -- hot start, mesh readers -- which open an existing
        archive and need its structure. Cached, since assembling walks
        every step's metadata.
        """
        if getattr(self, "archived_domain", None) is None:
            self.archived_domain = self.assemble_domain()
        return self.archived_domain

    def field_dataset(self, name, tCount):
        """The HDF5 dataset holding one field at one step, for reading back.

        Hot start supports exactly the two modes the archive can write:

        * **global** -- one assembled array per field, named
          ``<name>_t<step>``. Readable at any number of MPI tasks, since
          the array does not encode the decomposition.
        * **per-rank** -- one array per subdomain, named
          ``<name>_p<rank>_t<step>``. Readable only with the same number
          of tasks that wrote it, because rank *i* reads subdomain *i*.

        A third path used to exist: a separate ``<name>global.h5`` opened
        as ``hdfFileGlb`` and read with ``get_node``, which is a PyTables
        method that ``h5py.File`` does not have. It had been dead since the
        PyTables-to-h5py migration, and silently so -- the open was wrapped
        in a bare ``except: pass``, so it only surfaced when the file
        actually existed. Removed rather than repaired: a user writing
        either supported mode can hot start from it.

        Raises ``KeyError`` naming the mismatch rather than letting a
        missing dataset surface as a bare key error, since the usual cause
        is a per-rank archive being read at the wrong task count.
        """
        if self.global_sync:
            key = "{0:s}_t{1:d}".format(name, tCount)
        else:
            key = "{0:s}_p{1:s}_t{2:d}".format(
                name, repr(self.comm.rank()), tCount)
        try:
            return self.hdfFile["/" + key]
        except KeyError:
            pass
        if self.global_sync:
            raise KeyError(
                "%s has no dataset %r. This run is hot starting in global "
                "mode; the archive may have been written per-subdomain "
                "instead, in which case it must be read with global_sync "
                "off and the same number of MPI tasks."
                % (self.hdfFilename, key))
        import re
        pattern = re.compile(r"^%s_p(\d+)_t%d$" % (re.escape(name), tCount))
        written_by = sorted(int(m.group(1)) for m in
                            (pattern.match(k) for k in self.hdfFile) if m)
        raise KeyError(
            "%s has no dataset %r. A per-subdomain hot start needs the same "
            "number of MPI tasks that wrote the archive: this one holds %d "
            "subdomain(s) %s and this run has %d task(s). Either run with %d "
            "tasks or write the archive in global mode, which any task count "
            "can read."
            % (self.hdfFilename, key, len(written_by),
               written_by if len(written_by) < 8 else
               "0..%d" % (written_by[-1],),
               self.size, len(written_by) or self.size))

    def continue_from(self, tCount, mode=None, state_mode=None):
        """Make the archive continue after step ``tCount``, dropping later ones.

        A hot start resumes from the latest step at or before the requested
        time, which need not be the last archived. The steps after it
        belong to the run being continued, and the new run is about to
        write its own under the same numbers; left in the file, a shorter
        new run would leave the old tail to be read as part of the
        archive, and a later hot start could resume from it. Their grid
        metadata is deleted (the field arrays are replaced as the new run
        reaches them, or left unreferenced). Collective: every rank calls
        it with the same step. ``mode`` (continue or restart) and ``state_mode`` (full or dofs) of the hot start are
        recorded with it, when given.
        """
        self.n_datasets = tCount + 1
        self.archived_domain = None
        if self.hdfFile is not None:
            dropped = set()
            for name in self._collection_names():
                index = self.n_datasets
                while True:
                    key = self._metadata_dataset_name(name, index)
                    if key not in self.hdfFile:
                        break
                    dropped.add(self._metadata_time(self.hdfFile[key]))
                    del self.hdfFile[key]
                    index += 1
            self._record_hot_start(tCount, sorted(dropped), mode, state_mode)
            self._seedLiveDocument()
        self.comm.barrier()

    #: HDF5 root attribute holding the hot starts the archive has been through (a JSON list of
    #: ``{"time", "step", "dropped"}``): the instants a hot start dropped are replaced by the run it
    #: continues where that run reaches their times. Their times are the datasets
    #: ``ymf_archive_hot_start_<n>_dropped``.
    HOT_STARTS_ATTR = "ymf_archive_hot_starts"

    def _metadata_time(self, grid_array):
        """The time of one stored step."""
        if self._metadata_version() == 1:
            return float(self._v1_grids(grid_array)[0])
        return float(grid_array.attrs["Time"])

    def _hot_starts(self):
        """The hot-start records of this archive, oldest first, each with its ``dropped`` times."""
        import json
        if self.hdfFile is None:
            return []
        raw = self.hdfFile.attrs.get(self.HOT_STARTS_ATTR)
        if raw is None:
            return []
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8")
        records = json.loads(raw)
        for n, record in enumerate(records):
            key = "ymf_archive_hot_start_%d_dropped" % (n,)
            record["dropped_times"] = ([float(t) for t in self.hdfFile[key][()]] if key in self.hdfFile else [])
        return records

    def _record_hot_start(self, tCount, dropped, mode=None, state_mode=None):
        """Remember that a hot start from step ``tCount`` dropped the instants at the times ``dropped``.

        Nothing dropped, nothing recorded (a hot start at the final time leaves the file as it is). The
        times are kept so that the archive can say, when the continued run is done, which of them it
        replaced (a time reached again) and which were discarded.
        """
        import json
        if not dropped:
            return
        records = self._hot_starts()
        #the time of the step resumed from: any collection that has it (a space first archived late may not)
        time = next((self._metadata_time(self.hdfFile[key]) for key in
                     (self._metadata_dataset_name(name, tCount) for name in self._collection_names())
                     if key in self.hdfFile), min(dropped))
        n = len(records)
        records = [{k: r[k] for k in ("time", "step", "dropped", "mode", "state_mode") if k in r} for r in records]
        records.append(dict({"time": time, "step": int(tCount), "dropped": len(dropped)},
                            **{k: v for k, v in (("mode", mode), ("state_mode", state_mode)) if v is not None}))
        self.hdfFile.create_dataset("ymf_archive_hot_start_%d_dropped" % (n,), data=numpy.asarray(dropped, dtype="f8"))
        self.hdfFile.attrs[self.HOT_STARTS_ATTR] = json.dumps(records)

    def _replacements(self, domain):
        """Per hot start: ``{"time", "step", "dropped", "replaced"}``, ``replaced`` of the dropped instants being
        reached again in ``domain``; and the domain's ``replaced_instants`` as ymf records them."""
        have = {i["time"] for i in domain["times"]} if domain else set()
        records, replaced = [], {}
        for record in self._hot_starts():
            again = [t for t in record["dropped_times"] if t in have]
            for t in again:
                replaced[t] = replaced.get(t, 0) + 1
            records.append(dict({k: record[k] for k in ("time", "step", "dropped", "mode", "state_mode") if k in record},
                                replaced=len(again)))
        return records, [{"time": t, "count": n} for t, n in sorted(replaced.items())]

    def _seedLiveDocument(self):
        """On a hot start, begin the running document with the instants the run keeps.

        The run appends its own instants to the document; started empty, a run killed after a few steps would
        leave a document holding none of the history it continues (the HDF5 file would have it, the document of
        record not). Rewritten whole at close either way.
        """
        if not (self.writesDocument and self.writeIncrementalYmf) or self.readOnly:
            return
        try:
            from ymf.archive import write_ymf
            domain = self.assemble_domain()
            if not domain or not domain.get("times"):
                return
            path = self.documentPath()
            tmp = path + ".writing"
            write_ymf(domain, tmp, extra=self._document_extra(with_log=False, domain=domain))
            os.replace(tmp, path)
            self._liveYmfStarted = True
        except Exception as error:
            logEvent("Could not seed %s with the instants kept by the hot start (%s); the document will be "
                     "written at close" % (os.path.basename(self.documentPath()), error), level=1)

    def _metadata_dataset_name(self, collection_name, index):
        """Name of the HDF5 dataset holding one collection's step metadata."""
        return (collection_name + "_" + str(index)).replace(" ", "_")

    #: Whether each step is appended to the ``.ymf`` as it is produced, so
    #: that the archive of record is current during the run rather than only
    #: after a clean close. Appending is constant work per step -- see
    #: :meth:`_appendLiveStep` -- so this is on by default. Set False to
    #: restore the write-at-close-only behaviour.
    writeIncrementalYmf = True

    def _appendLiveStep(self, live_steps):
        """Append this timestep to the running document.

        One record for the instant, appended and flushed. Master already
        holds the grids, so this costs no HDF5 read and no YAML parse, and
        because it appends rather than rewrites it costs the same whether
        the archive holds ten steps or ten thousand.

        The first call writes the header document -- the archive version and
        an empty domain -- which the records are then appended to. The
        header is written to a temporary file and renamed so that a reader
        arriving mid-write never sees half of it; the records after it need
        no such care, since each ends with the document-end marker that
        tells a reader it is complete.

        Failures are logged and swallowed, the import among them: an ymf
        too old to have ``append_step`` should cost the run its live
        document, not the run. The authoritative document is still written
        at close from the HDF5 file, and the steps already in the archive
        matter more than this one.
        """
        path = self.documentPath()
        try:
            from ymf.archive import append_step, new_domain, write_ymf
            if not self._liveYmfStarted:
                tmp = path + ".writing"
                write_ymf(new_domain(), tmp,
                          extra=self._document_extra(with_log=False))
                os.replace(tmp, path)
                self._liveYmfStarted = True
            #One record per instant: every space archived at this time, so a
            #run killed here has the whole instant or none of it.
            instants = []
            for _, name, t, grids in live_steps:
                if self.uniformSteps:
                    g = grids[0]
                    space = {"topology": g["topology"],
                             "geometry": g["geometry"],
                             "attributes": g.get("attributes", [])}
                else:
                    space = {"spatial_collection": grids}
                if instants and instants[-1]["time"] == t \
                        and name not in instants[-1]["spaces"]:
                    instants[-1]["spaces"][name] = space
                else:
                    instants.append({"time": t, "spaces": {name: space}})
            for instant in instants:
                append_step(path, instant)
        except Exception as error:
            if not self._liveYmfWarned:
                self._liveYmfWarned = True
                logEvent("Could not update %s during the run (%s); the "
                         "archive is unaffected and the document will be "
                         "written at close"
                         % (os.path.basename(path), error), level=1)

    def gatherAndWriteTimes(self):
        """Assemble the whole archive document and write it out.

        Reads back the per-step, per-rank grid metadata that
        :meth:`allGatherIncremental` stashed in the HDF5 file as YAML,
        builds a single ymf domain from it, and writes that domain as the
        ``.ymf`` archive of record. An ``.xmf`` for viewers is derived from
        it on demand by ``ymf2xmf``, rather than written by every run.
        """
        from ymf.archive import write_ymf

        if self.inline:
            #an inline archive has no HDF5 metadata: the document was built
            #a step at a time, values and all
            domain = self._inlineDomain
        else:
            domain = self.assemble_domain()
        #keep the assembled domain: it is the archive's representation, and
        #callers that used to inspect the XML tree want this instead
        self.archived_domain = domain
        if domain is None:
            #a text archive keeps its arrays in files and its grid metadata
            #nowhere: there is no HDF5 file to have stored it in
            logEvent("Text archive %s: no grid metadata to write"
                     % (self.filename,))
            return
        ymf_path = self.documentPath()
        if self.hdfFile is not None:
            _, replaced = self._replacements(domain)
            if replaced:
                domain["replaced_instants"] = replaced
        write_ymf(domain, ymf_path, extra=self._document_extra(with_log=True, domain=domain))
        logEvent("Wrote YMF archive %s (ymf2xmf %s writes an .xmf for viewers)"
                 % (ymf_path, os.path.basename(ymf_path)))

    def close(self):
        logEvent("Closing Archive")
        if not self.readOnly:
            self._writeAliases()
        if self.writesDocument and not self.readOnly:
            self.gatherAndWriteTimes()
        if self.hdfFile is not None:
            self.hdfFile.close()
        logEvent("Done Closing Archive")
    def allGatherIncremental(self):
        """Stash this timestep's grid metadata in the HDF5 file.

        Each rank turns its own ``<Grid>`` element into a ymf grid dict,
        serializes it to YAML, and the collection of them is written into a
        dataset named ``<collection>_<step>``.
        :meth:`gatherAndWriteTimes` reads them back at close and assembles
        the whole document.

        Three things changed here relative to the XML version:

        * The payload is YAML describing a ymf grid dict, not an XDMF
          fragment. Parsing an element into a dict at this boundary is a
          bridge -- the writers still build elements (Phase 1 of the
          campaign is unfinished), and when they build dicts directly this
          parse disappears.
        * Grids cross MPI as dicts rather than as pickled
          ``ElementTree.Element`` objects.
        * The collective agreement on the dataset width is an
          ``allreduce(MAX)`` over each rank's own encoded length, not a
          ``Bcast`` of a maximum only master could compute. Master no
          longer needs every grid in hand before the dataset can be sized.
          A fixed width is still required: parallel HDF5 rejects
          variable-length datatypes outright ("Parallel IO does not support
          writing VL or region reference datatypes yet"), so
          ``h5py.string_dtype()`` is not an option here.
        """
        from mpi4py import MPI
        from ymf.archive import dump_grid

        logEvent("Gathering Archive Time step")
        self.comm.barrier()
        Domain = self.domain

        comm_world = self.comm.comm.tompi4py()
        if self.hdfFile is not None:
            self.hdfFile.attrs[self.METADATA_VERSION_ATTR] = \
                self.METADATA_FORMAT_VERSION
            #Record the collection names, in order, so a reader can find the
            #metadata without inferring names from dataset spellings. A
            #collection name may itself contain underscores and digits
            #(Mesh_c0p2_Lagrange), so pattern-matching <name>_<step> against
            #the file's keys is guessy where this is not. Written by every
            #rank with the same value, since attribute writes are collective.
            self.hdfFile.attrs[self.COLLECTIONS_ATTR] = "\n".join(
                c.name for c in Domain)
            self.hdfFile.attrs[self.GLOBAL_SYNC_ATTR] = \
                1 if self.global_sync else 0
            self.hdfFile.attrs[self.DOCUMENT_ATTR] = self.document

        #who holds this step's grids, and writes them: with one file, master
        #gathers the ranks' grids (or holds the one global grid); with
        #per-rank files every rank records its own grid in its own file, and
        #for a global document master gathers them as well, to describe the
        #spatial collection the ranks' files make up
        gather = (not self.global_sync) and (
            self.driver != "per-rank" or self.document == "global")
        live_steps = []
        for i, TemporalGridCollection in enumerate(Domain):
            local_grid = TemporalGridCollection.grid
            if local_grid is None:
                raise RuntimeError(
                    "archive collection %r has no grid for this step: every "
                    "collection is written at every archived instant"
                    % (TemporalGridCollection.name,))
            if local_grid["topology"] is None or local_grid["geometry"] is None:
                raise RuntimeError(
                    "archive collection %r: the grid for t=%r has no %s"
                    % (TemporalGridCollection.name, TemporalGridCollection.time,
                       "topology" if local_grid["topology"] is None else "geometry"))
            t = TemporalGridCollection.time
            TimeAttrib = repr(t)

            #the grids this rank records: the step's, on master (one per
            #rank, or the one global grid); its own, on a rank with its own
            #file
            if gather:
                gathered = comm_world.gather(local_grid)
            else:
                gathered = None
            if self.comm.isMaster():
                grid_dicts = gathered if gather else [local_grid]
            else:
                grid_dicts = [local_grid] if self.driver == "per-rank" else None
            if self.inline:
                #no file: master replaces every dataset reference with the
                #values it was handed and keeps the step in the document
                if self.comm.isMaster():
                    grid_dicts = [self._inlineGrid(g) for g in grid_dicts]
                    self._inlineStep(TemporalGridCollection.name, t, grid_dicts)
                    live_steps.append((i, TemporalGridCollection.name,
                                       t, grid_dicts))
                continue
            payloads = ([dump_grid(g).encode("utf-8") for g in grid_dicts]
                        if grid_dicts is not None else [])

            #every rank must create the dataset with the same width, so agree
            #on it collectively. Each rank contributes the length it knows.
            #(Per-rank files need no agreement; the allreduce is harmless.)
            local_width = max((len(pl) for pl in payloads), default=0)
            width = comm_world.allreduce(local_width, op=MPI.MAX)
            width = max(int(width), 1)

            dataset_name = self._metadata_dataset_name(
                TemporalGridCollection.name, self.n_datasets)
            if self.hdfFile is not None:
                n_rows = len(payloads) if self.driver == "per-rank" else (
                    self.size if gather else 1)
                grid_data = self._dataset(dataset_name, (n_rows,),
                                          '|S'+str(width))
                grid_data.attrs['Time'] = TimeAttrib
                for j, payload in enumerate(payloads):
                    grid_data[j] = payload
            if self.writesDocument and self.hdfFile is not None:
                #the writer of a document already holds its step's grids, so
                #the running document costs no extra read and no extra parse
                live_steps.append((i, TemporalGridCollection.name,
                                   t, grid_dicts))
        self.n_datasets += 1
        if live_steps and self.writeIncrementalYmf:
            self._appendLiveStep(live_steps)
        logEvent("Done Gathering Archive Time Step")
    def sync(self):
        logEvent("Syncing Archive",level=3)
        memory()
        self._writeAliases()
        self.allGatherIncremental()
        #the step is stored; drop its grids so the domain stays one step deep
        self.domain.clear_step()
        #the barriers are collective: every rank takes them, whether or not
        #it holds the file (with the serial driver only master does)
        self.comm.barrier()
        if self.hdfFile is not None:
            self.hdfFile.flush()
        self.comm.barrier()
        logEvent("Done Syncing Archive",level=3)
        logEvent(memory("Syncing Archive"),level=4)
    def create_dataset_async(self,name,data):
        """Write each rank's own array under its own name.

        With the mpio driver every rank creates every dataset (creation is
        collective) and fills its own. With the serial driver, or inline,
        the arrays are gathered to master, which writes (or keeps) them.
        """
        comm_world = self.comm.comm.tompi4py()
        if self.driver == "per-rank":
            self._store(name, numpy.asarray(data))
            return
        if self.driver == "mpio" and not self.inline:
            metadata = comm_world.allgather((name,data.shape,data.dtype))
            for i,m in enumerate(metadata):
                dataset = self._dataset(m[0], m[1], m[2])
                if i == self.rank:
                    dataset[:] = data
            return
        data = numpy.asarray(data)
        meta = comm_world.gather((name, data.shape, data.dtype.str))
        targets = []
        if self.comm.isMaster():
            for piece_name, shape, dtype in meta:
                targets.append(numpy.empty(shape, dtype) if self.inline else self._dataset(piece_name, shape, dtype))
        def write(r, lo, rows):
            if len(targets[r].shape) == 0:
                targets[r][()] = rows.reshape(())
            else:
                targets[r][lo:lo + rows.shape[0]] = rows
        self._rows_to_master(data, [(shape, dtype) for _, shape, dtype in meta or []], write)
        if self.comm.isMaster() and self.inline:
            for (piece_name, _, _), target in zip(meta, targets):
                self._inlineArrays[piece_name] = target
    def create_dataset_sync(self,name,offsets,data):
        """Write one global array, each rank contributing the slice it owns.

        With the mpio driver the dataset is created collectively and every
        rank writes its slice. With the serial driver, or inline, the
        slices are gathered to master and assembled there. Per-rank files
        cannot hold a global array, which is why that driver turns
        global_sync off.
        """
        if self.driver == "per-rank":
            raise RuntimeError(
                "a global array (%s) cannot be written across per-rank files; "
                "the per-rank driver turns global_sync off, so this is a writer "
                "that ignored ar.global_sync" % (name,))
        if self.driver == "mpio" and not self.inline:
            dataset = self._dataset(name, tuple([offsets[-1]]+list(data.shape[1:])),
                                    data.dtype)
            dataset[offsets[self.rank]:offsets[self.rank+1]] = data
            return
        comm_world = self.comm.comm.tompi4py()
        data = numpy.asarray(data)
        meta = comm_world.gather((data.shape, data.dtype.str))
        full = None
        if self.comm.isMaster():
            shape = tuple([int(offsets[-1])]+list(data.shape[1:]))
            full = numpy.empty(shape, data.dtype) if self.inline else self._dataset(name, shape, data.dtype)
        def write(r, lo, rows):
            first = int(offsets[r]) + lo
            full[first:first + rows.shape[0]] = rows
        self._rows_to_master(data, meta, write)
        if self.comm.isMaster() and self.inline:
            self._inlineArrays[name] = full

    #: the most bytes one message carries when the serial driver (or an inline document) brings a rank's
    #: array to master. MPI counts are 32-bit ints in Intel MPI 2021 and others: a pickled gather of more
    #: than 2 GiB raises "Invalid argument" there (Mike 954316, QB 1202709), and a gather puts every rank's
    #: array on master at once, twice over with the copy it assembles (318 of 335 GB on a Carpenter node).
    TRANSFER_CHUNK_BYTES = 1 << 28
    #: the tag of those messages (point to point on the world communicator, received in rank order)
    TRANSFER_TAG = 7213

    def _rows_to_master(self, data, meta, write):
        """Bring every rank's array to master one rank and one piece at a time.

        ``data`` is this rank's array; on master ``meta`` lists every rank's ``(shape, dtype)`` (it is
        ignored elsewhere). Master calls ``write(rank, first_row, rows)`` for each non-empty piece, in rank order,
        rank 0's own array in one call; the other ranks send theirs in pieces of whole rows of at most
        :attr:`TRANSFER_CHUNK_BYTES` (one row when a row is larger), received into one reused buffer. So
        master never holds another rank's array whole, and no message reaches MPI's 32-bit count limit.
        A 0-d array travels as one row of one item. Collective over the world communicator.
        """
        from mpi4py import MPI
        comm_world = self.comm.comm.tompi4py()
        def pieces(shape, dtype):
            rows = int(shape[0]) if len(shape) else 1
            rowbytes = int(numpy.prod(shape[1:], dtype='int64')) * numpy.dtype(dtype).itemsize
            return rows, max(1, self.TRANSFER_CHUNK_BYTES // max(1, rowbytes))
        data = numpy.ascontiguousarray(data)
        if not self.comm.isMaster():
            rows, step = pieces(data.shape, data.dtype)
            flat = data.reshape((rows,) + data.shape[1:])
            for lo in range(0, rows, step):
                piece = flat[lo:lo + step]
                if piece.size:
                    comm_world.Send([piece, piece.nbytes, MPI.BYTE], dest=0, tag=self.TRANSFER_TAG)
            return
        if data.size:
            write(0, 0, data.reshape((pieces(data.shape, data.dtype)[0],) + data.shape[1:]))
        for r in range(1, self.size):
            shape, dtype = meta[r]
            shape = tuple(int(n) for n in shape)
            rows, step = pieces(shape, dtype)
            buffer = numpy.empty((min(step, rows),) + shape[1:], dtype)
            for lo in range(0, rows, step):
                piece = buffer[:min(step, rows - lo)]
                if piece.size:
                    comm_world.Recv([piece, piece.nbytes, MPI.BYTE], source=r, tag=self.TRANSFER_TAG)
                    write(r, lo, piece)
    #: the companions of a records dataset ``<name>`` (:meth:`create_rank_records`)
    RECORDS_INDEX_SUFFIX = ".index"
    RECORDS_KEYS_SUFFIX = ".keys"

    def create_rank_records(self, name, records):
        """Write each rank's own named arrays, of any shapes, in three datasets.

        ``records`` is a list of ``(key, array)``; every rank passes the same
        keys in the same order, and the arrays can differ from rank to rank in
        shape (and in numeric type, which is promoted to one type per key).
        Whatever the number of ranks and of keys, the file gets three
        datasets: ``<name>``, the ranks' arrays as bytes, one rank after the
        other; ``<name>.index``, one row per rank (its rank, where its bytes
        start and how many there are, and where each key's array starts and
        its shape); and ``<name>.keys``, the keys and their types.
        :meth:`read_rank_records` gives a rank its own records back.

        Writing one dataset per rank and key instead (``create_dataset_async``
        once per key) makes ranks x keys datasets, all created by every rank
        under the mpio driver: at 1,536 ranks and dozens of keys that broke
        HDF5's collective metadata cache on the first write.

        Collective. Returns False, and writes nothing, when the ranks do not
        pass the same keys or a key's types cannot be promoted to one.
        """
        import hashlib, json, zlib
        from mpi4py import MPI
        self.__dict__.setdefault("_records_cache", {}).pop(name, None)
        comm_world = self.comm.comm.tompi4py()
        keys = [str(k) for k, _ in records]
        arrays = [numpy.ascontiguousarray(a) for _, a in records]
        #what every rank must agree on is checked with reductions of a few
        #numbers: an allgather of every rank's keys, types and shapes is
        #ranks x keys strings to every rank (~10 MB each at 4,096 ranks)
        digest = hashlib.sha256(json.dumps(keys).encode()).hexdigest()
        if not comm_world.allreduce(int(comm_world.bcast(digest, root=0) == digest), op=MPI.MIN):
            return False
        codes = numpy.array([zlib.crc32(a.dtype.str.encode()) for a in arrays], dtype='int64')
        lo, hi = codes.copy(), codes.copy()
        comm_world.Allreduce(MPI.IN_PLACE, lo, op=MPI.MIN)
        comm_world.Allreduce(MPI.IN_PLACE, hi, op=MPI.MAX)
        dtypes = [a.dtype for a in arrays]
        mixed = [j for j in range(len(keys)) if lo[j] != hi[j]]
        if mixed:
            #rare: a key whose type differs between ranks (an int here, a
            #float there) is promoted to one type
            everyone = comm_world.allgather([arrays[j].dtype.str for j in mixed])
            for i, j in enumerate(mixed):
                kinds = {numpy.dtype(e[i]) for e in everyone}
                if not all(d.kind in "biuf" for d in kinds):
                    return False
                dtypes[j] = numpy.result_type(*kinds)
        maxndim = comm_world.allreduce(max([a.ndim for a in arrays], default=0), op=MPI.MAX)
        #this rank's row of the index: rank, start, nbytes, then for each key
        #its offset in the rank's bytes, ndim and shape (zeros past ndim)
        width = 3 + len(keys) * (2 + maxndim)
        row = numpy.zeros((1, width), dtype='int64')
        offset = 0
        for j, (a, d) in enumerate(zip(arrays, dtypes)):
            c = 3 + j * (2 + maxndim)
            row[0, c] = offset
            row[0, c + 1] = a.ndim
            row[0, c + 2:c + 2 + a.ndim] = a.shape
            offset += a.size * d.itemsize
        start = comm_world.exscan(offset) if self.size > 1 else 0
        start = 0 if start is None else start
        total = comm_world.allreduce(offset, op=MPI.SUM)
        row[0, :3] = (self.rank, start, offset)
        #master assembles the index (fixed-width rows: one Gather)
        index = numpy.zeros((self.size, width), dtype='int64') if self.rank == 0 else None
        if self.driver != "per-rank":
            comm_world.Gather(row, index, root=0)
        #the rank's bytes, filled in place (a join of tobytes() held them twice over)
        mine = numpy.empty((offset,), dtype='uint8')
        for j, (a, d) in enumerate(zip(arrays, dtypes)):
            first = int(row[0, 3 + j * (2 + maxndim)])
            if a.size:
                mine[first:first + a.size * d.itemsize] = numpy.ascontiguousarray(a, dtype=d).reshape(-1).view('uint8')
        meta = numpy.frombuffer(json.dumps({"keys": keys, "dtypes": [d.str for d in dtypes]}).encode(),
                                dtype='uint8')
        index_name = name + self.RECORDS_INDEX_SUFFIX
        keys_name = name + self.RECORDS_KEYS_SUFFIX
        if self.driver == "per-rank":
            row[0, 1] = 0
            self._store(name, mine)
            self._store(index_name, row)
            self._store(keys_name, meta)
            return True
        if self.driver == "mpio" and not self.inline:
            #every rank creates the same three datasets; each writes its bytes
            data = self._dataset(name, (total,), 'uint8')
            if offset:
                data[start:start + offset] = mine
            dataset = self._dataset(index_name, (self.size, width), 'int64')
            if self.rank == 0:
                dataset[...] = index
            dataset = self._dataset(keys_name, meta.shape, meta.dtype)
            if self.rank == 0 and meta.size:
                dataset[...] = meta
            return True
        #the serial driver: master writes the ranks' bytes one rank and one piece at a time (_rows_to_master)
        target = None
        if self.comm.isMaster():
            target = numpy.empty((total,), 'uint8') if self.inline else self._dataset(name, (total,), 'uint8')
        def write(r, lo, piece):
            first = int(index[r, 1]) + lo
            target[first:first + piece.shape[0]] = piece
        self._rows_to_master(mine, None if index is None else [((int(n),), 'uint8') for n in index[:, 2]], write)
        if self.comm.isMaster():
            if self.inline:
                self._inlineArrays[name] = target
            self._store(index_name, index)
            self._store(keys_name, meta)
        return True

    def has_rank_records(self, name):
        """Whether the file holds records written by :meth:`create_rank_records` under ``name``."""
        return self.hdfFile is not None and name + self.RECORDS_KEYS_SUFFIX in self.hdfFile

    def rank_records_count(self, name):
        """How many ranks wrote the records under ``name`` (0 when there are none)."""
        if not self.has_rank_records(name):
            return 0
        return int(self.hdfFile[name + self.RECORDS_INDEX_SUFFIX].shape[0])

    def read_rank_records(self, name, rank=None, keys=None):
        """A rank's ``(key, array)`` list written by :meth:`create_rank_records`, or None.

        ``rank`` is the writing rank whose records to read (default: this rank's own, which is what the same
        partition reads back); ``keys`` limits the list to those keys, and only their bytes are read (a hot start
        on another partition reads the headers of every old rank and the arrays of the ones it overlaps).
        None when the file holds no records under ``name`` or none for that rank. Not collective: each rank
        reads its own row and bytes.
        """
        import json
        if not self.has_rank_records(name):
            return None
        rank = self.rank if rank is None else int(rank)
        hdf = self.hdfFile
        # the keys and the index are read once per file: a hot start on another partition reads one row of the
        # index and a few bytes for each of the (up to thousands of) old ranks, and each read parsed the keys' JSON
        # and went back to the file for the row
        cache = self.__dict__.setdefault("_records_cache", {})   # {name: (file, keys, index, bytes dataset)}
        cached = cache.get(name)
        if cached is None or cached[0] is not hdf:
            meta = json.loads(bytes(hdf[name + self.RECORDS_KEYS_SUFFIX][...]).decode())
            cached = (hdf, meta, hdf[name + self.RECORDS_INDEX_SUFFIX][...], hdf[name])
            cache[name] = cached
        _, meta, index, data = cached
        row = None
        if rank < index.shape[0]:
            row = index[rank]
            if row[0] != rank:
                row = None
        if row is None and index.shape[0]:
            hits = numpy.flatnonzero(index[:, 0] == rank)
            row = index[int(hits[0])] if hits.size else None
        if row is None:
            return None
        lo, n = int(row[1]), int(row[2])
        wanted = None if keys is None else set(keys)
        whole = data[lo:lo + n] if (n and wanted is None) else None
        keys_all, dtypes = meta["keys"], [numpy.dtype(d) for d in meta["dtypes"]]
        maxndim = (index.shape[1] - 3) // len(keys_all) - 2 if keys_all else 0
        out = []
        for j, (key, dtype) in enumerate(zip(keys_all, dtypes)):
            if wanted is not None and key not in wanted:
                continue
            c = 3 + j * (2 + maxndim)
            offset, ndim = int(row[c]), int(row[c + 1])
            shape = tuple(int(s) for s in row[c + 2:c + 2 + ndim])
            count = int(numpy.prod(shape, dtype='int64'))
            if count:
                if whole is None:
                    nbytes = count * dtype.itemsize
                    piece = data[lo + offset:lo + offset + nbytes]
                    value = numpy.frombuffer(piece, dtype=dtype, count=count).reshape(shape).copy()
                else:
                    value = numpy.frombuffer(whole, dtype=dtype, count=count, offset=offset).reshape(shape).copy()
            else:
                value = numpy.empty(shape, dtype=dtype)
            out.append((key, value))
        return out

    def read_all_rank_records(self, name, key):
        """The array under ``key`` of every writing rank, stacked by rank, or None.

        One read of the whole records dataset: for records that are small and the same shape on every rank (a box of
        nodes, 48 bytes) that is one read where :meth:`read_rank_records` is one per rank, and a read of a few bytes
        in a file of tens of gigabytes took 20 ms (Mike, Lustre, 1,536 old ranks: half a minute per model).
        None when the file holds no records under ``name``, ``key`` is not one of them or the ranks' shapes differ.
        Not collective."""
        import json
        if not self.has_rank_records(name):
            return None
        hdf = self.hdfFile
        meta = json.loads(bytes(hdf[name + self.RECORDS_KEYS_SUFFIX][...]).decode())
        if key not in meta["keys"]:
            return None
        j = meta["keys"].index(key)
        dtype = numpy.dtype(meta["dtypes"][j])
        index = hdf[name + self.RECORDS_INDEX_SUFFIX][...]
        maxndim = (index.shape[1] - 3) // len(meta["keys"]) - 2
        c = 3 + j * (2 + maxndim)
        ndims = index[:, c + 1]
        if not len(index) or not numpy.all(ndims == ndims[0]):
            return None
        shape = index[:, c + 2:c + 2 + int(ndims[0])]
        if not numpy.all(shape == shape[0]):
            return None
        index = index[numpy.argsort(index[:, 0], kind="stable")]       # by writing rank
        total = int((index[:, 1] + index[:, 2]).max())
        data = hdf[name][0:total] if total else numpy.zeros(0, dtype='uint8')
        count = int(numpy.prod(shape[0], dtype='int64'))
        out = numpy.empty((len(index),) + tuple(int(s) for s in shape[0]), dtype=dtype)
        for r, row in enumerate(index):
            first = int(row[1]) + int(row[c])
            out[r] = numpy.frombuffer(data, dtype=dtype, count=count, offset=first).reshape(out.shape[1:])
        return out

    def _store(self, name, array):
        """Master keeps an assembled array: in the file, or for the inline document."""
        if self.inline:
            self._inlineArrays[name] = array
        else:
            self._dataset(name, array.shape, array.dtype)[...] = array

    def _dataset(self, name, shape, dtype):
        """The dataset ``name`` with this shape and type, creating it if need be.

        A hot start continues from a step that may not be the last one
        archived, and the steps after it are written again under the names
        they had. The dataset is reused when it fits and replaced when it
        does not (a different mesh, rank count, or metadata width), instead
        of failing as ``create_dataset`` does or, as the metadata writer
        did, writing a longer payload into a shorter fixed-width string
        and truncating it. Creation and deletion are collective under the
        mpio driver, and every rank calls this with the same arguments.
        """
        dtype = numpy.dtype(dtype)
        if isinstance(self.hdfFile.get(name, getlink=True), h5py.SoftLink):
            #a mesh array's alias (_writeAliases) from the run being continued: the step writes its own now,
            #which must not go into the array the link names
            del self.hdfFile[name]
        if name in self.hdfFile:
            existing = self.hdfFile[name]
            if existing.shape == tuple(shape) and existing.dtype == dtype:
                return existing
            del self.hdfFile[name]
        return self.hdfFile.create_dataset(name, shape=tuple(shape), dtype=dtype)

    def _inlineGrid(self, grid):
        """A copy of ``grid`` with every dataset reference replaced by its values.

        The writers describe each array by the dataset name it would have
        had in the ``.h5``; an inline archive has no ``.h5``, so master
        swaps the values it was handed (:meth:`_store`) into the document.
        A reference with no values behind it is a writer that described an
        array it never wrote, and is refused rather than left dangling.
        """
        import copy
        from ymf.archive import data_item_for
        g = copy.deepcopy(grid)
        prefix = self.hdfFilename + ":/"

        def swap(owner):
            item = owner["data_item"]
            reference = item.get("data")
            if reference is None or not reference.startswith(prefix):
                return
            name = reference[len(prefix):]
            if name not in self._inlineArrays:
                raise RuntimeError(
                    "inline archive: the document refers to dataset %r but no "
                    "values were written for it" % (name,))
            owner["data_item"] = data_item_for(self._inlineArrays[name], inline=True,
                                               dimensions=item["dimensions"])
        swap(g["topology"])
        swap(g["geometry"])
        for a in g.get("attributes", []):
            swap(a)
        return g

    def _inlineStep(self, name, t, grids):
        """Append one step to the inline document, creating its collection at need."""
        from ymf.archive import add_spatial_step, add_uniform_step, new_domain
        if self._inlineDomain is None:
            self._inlineDomain = new_domain()
        if self.global_sync:
            g = grids[0]
            add_uniform_step(self._inlineDomain, t, g["topology"], g["geometry"],
                             g.get("attributes", []), collection=name)
        else:
            add_spatial_step(self._inlineDomain, t, grids, collection=name)

    def write_field(self, grid, name, data, tCount,
                    center="Node", rank="Scalar", dimensions=None,
                    sync_offsets=None, sync_data=None, dataset=None,
                    text_stem=None, write_data=True):
        """Attach one field to ``grid`` and write its array. Returns the data item.

        This is the single place an attribute and its data item get built.
        Before it existed, that eight-line block was written out by hand at
        roughly fifty call sites across Archiver.py, FemTools.py and
        MeshTools.py, each repeating the same four-way branch on
        ``global_sync`` and ``hdfFile``. Two consequences of that
        duplication worth knowing about:

        * ``DataType`` and ``Precision`` were hardcoded per call site --
          usually ``Float``/``8``. A ``float32`` field was therefore
          described to consumers as 8-byte, which a viewer reads as
          garbage. Here they come from the array's own dtype via
          :func:`ymf.archive.data_item_for`, so they cannot disagree with
          the data.
        * The sidecar reference for the text fallback had to be attached
          to the right DataItem by hand, and at ``Archiver.py:1475`` it
          wasn't -- the reference for one field landed on another field's
          DataItem. Here it is part of the data item this call creates,
          so that class of bug is not expressible.

        Parameters
        ----------
        grid : dict
            The ymf grid dict to attach the attribute to, from
            :meth:`write_grid`.
        name : str
            Field name, used for both the attribute and the dataset.
        data : numpy.ndarray
            The values to write. In the ``global_sync`` case this is the
            full local array and ``sync_data`` is the owned slice actually
            written; ``data`` is still used for its dtype.
        dimensions : sequence of int, optional
            The logical shape to declare. Required when it differs from
            ``data.shape``, which it does for ``global_sync`` writes: the
            DataItem describes the *global* array while each rank
            contributes only the part it owns.
        sync_offsets, sync_data :
            Passed to :meth:`create_dataset_sync` for ``global_sync``
            writes.
        dataset : str, optional
            Overrides the HDF5 dataset name. The default follows the
            convention most call sites use -- ``<name>_t<tCount>`` when
            synchronized, ``<name>_p<rank>_t<tCount>`` otherwise -- but a
            few writers predate it and use their own. Those pass their name
            explicitly so that converting them does not rename datasets
            inside existing archives.
        text_stem : str, optional
            Overrides the sidecar filename stem for the text fallback,
            which defaults to ``<name><tCount>``.
        write_data : bool
            False attaches the attribute without writing its array, for a
            field whose array was written at an earlier step and is
            referenced again (the mesh writers' local-to-global maps).
        """
        from ymf.archive import attribute, data_item_for

        if dataset is not None:
            dataset_name = dataset
        elif self.global_sync:
            dataset_name = "{0:s}_t{1:d}".format(name, tCount)
        else:
            dataset_name = "{0:s}_p{1:s}_t{2:d}".format(
                name, repr(self.comm.rank()), tCount)

        if text_stem is None:
            text_stem = "{0:s}{1:d}".format(name, tCount)
        #textDataDir only exists when the archive was opened with
        #useTextArchive=True, so it must not be touched on the HDF5 path
        text_path = ("{0:s}/{1:s}.txt".format(self.textDataDir, text_stem)
                     if not self.writesDatasets else None)

        item = data_item_for(
            data,
            data="{0:s}:/{1:s}".format(self.hdfFilename, dataset_name)
            if self.writesDatasets else None,
            include="./" + text_path if not self.writesDatasets else None,
            dimensions=list(data.shape) if dimensions is None else dimensions,
            #On a genuinely parallel collective write the DataItem
            #describes the assembled global array while `data` is this
            #rank's slice, present only for its dtype, so the declared
            #dimensions are larger than the array by design and checking
            #them would reject a correct write.
            #
            #The check stays on for size==1, where global and local
            #coincide: that is the case where a declared size that does not
            #match the data means a genuinely malformed archive, and it is
            #how the phi_s corruption was found. Narrowing rather than
            #disabling keeps that safety net for the common serial run.
            check=not (self.global_sync and self.size > 1),
        )
        grid["attributes"].append(
            attribute(name, item, center=center, attribute_type=rank))

        if not write_data:
            self._aliasEarlierStep(dataset_name, tCount)
            return item
        if self.writesDatasets:
            if self.global_sync:
                self.create_dataset_sync(dataset_name,
                                         offsets=sync_offsets,
                                         data=sync_data)
            else:
                self.create_dataset_async(dataset_name, data=data)
        else:
            assert not self.global_sync, \
                "global_sync is not supported with text heavy data"
            numpy.savetxt(text_path, data)
        return item

    def write_grid(self, collection, grid_name, t, tCount):
        """Start the grid of one timestep of a mesh. Returns the grid dict.

        ``collection`` is the :class:`ArchiveCollection` of the space; the
        grid becomes its current one, and the collection records the time
        (what used to be the ``<Time>`` element). The writers then fill
        it with :meth:`write_topology`, :meth:`write_geometry` and
        :meth:`write_field`.
        """
        self._gridStep = tCount
        return collection.new_grid(t, tCount, grid_name)

    def _aliasEarlierStep(self, dataset, step):
        """Record that the grid of ``step`` names ``dataset``, a mesh array of an earlier step (mesh_step), so that
        the name it would have had at ``step`` is made a soft link to it: a reader that opens the mesh arrays by
        their per-step names (``nodesSpatial_Domain%d % step``, post-processing scripts, several tests) still finds
        them, at no cost in array bytes. A dataset name ends with the step it was written at."""
        import re
        if step is None or not self.writesDatasets:
            return
        m = re.match(r"^(.*\D)(\d+)$", dataset)
        if m is not None and int(m.group(2)) < step:
            self.__dict__.setdefault("_meshAliases", []).append((m.group(1) + str(step), dataset))

    def _writeAliases(self):
        """Make the recorded aliases soft links in the file (collective: every rank calls it, at sync and close).

        Under the mpio driver link creation is collective, so the ranks' aliases are gathered and every rank
        creates every link, as create_dataset_async creates every dataset; with the serial driver master
        creates them all; with per-rank files each rank its own. A name that is already there (a later step of a
        run being continued after a hot start) is replaced."""
        aliases, self._meshAliases = self.__dict__.get("_meshAliases", []), []
        if self.inline or not self.writesDatasets:
            return
        if self.driver != "per-rank" and self.size > 1:
            aliases = [a for rank in self.comm.comm.tompi4py().allgather(aliases) for a in rank]
        aliases = sorted(set(aliases))
        if self.hdfFile is None or not aliases:
            return
        for name, target in aliases:
            if name in self.hdfFile or self.hdfFile.get(name, getlink=True) is not None:
                del self.hdfFile[name]
            self.hdfFile[name] = h5py.SoftLink("/" + target)

    #: what each kind of mesh array is made from (MeshTools.Mesh.archiveEpoch)
    MESH_TOPOLOGY = ("topology",)
    MESH_GEOMETRY = ("geometry",)
    MESH_MATERIALS = ("materials",)
    #: an array made from both, such as a space's own vertex copies or quadrature points
    MESH_ALL = ("topology", "geometry")

    def mesh_step(self, key, tCount, mesh, force=False, kinds=MESH_ALL):
        """The step whose dataset holds the mesh array ``key`` at step ``tCount``, and whether to write it now.

        A mesh array is written only when what it is made from changed: ``kinds`` names the parts of the mesh
        it depends on (topology: the connectivity, the local-to-global maps and the input numbering; geometry:
        the node coordinates; materials: the material types), and ``mesh.archiveEpoch`` says whether they
        changed since this archive last wrote ``key``. When they did not, the array is not written again and
        the grid of step ``tCount`` names the dataset of the step it was written at: a static mesh is in the
        file once, and every reader that follows the grid's references (ymf, ``readArchiveDomain``, the mesh
        readers, ``gatherTimes``) gets it from there. ``force`` (the writers' ``init or meshChanged``) writes
        it whatever the epoch says.

        ``key`` is the dataset name without the step: the same on every pass, unique in this archive.
        Collective (the epoch is), and the answer is the same on every rank: every rank writes, or none does.
        A key this archive has not written yet (the first frame, or the first after a hot start) is written.
        """
        epoch = mesh.archiveEpoch(self.comm, kinds, tCount)
        steps = self.__dict__.setdefault("_meshSteps", {})
        written = steps.get(key)
        if force or written is None or written[1] != epoch:
            steps[key] = (tCount, epoch)
            return tCount, True
        return written[0], False

    def frame_mesh_mismatch(self, tCount, mesh, name="Spatial_Domain"):
        """Why the mesh of archived step ``tCount`` is not ``mesh``, or None when it is (or cannot be told).

        For a hot start, before the fields of that step are read onto ``mesh`` (this rank's subdomain mesh):
        the step's grid of ``Mesh <name>`` declares its element and node counts (this rank's grid, or the global
        one with global_sync), and a mesh whose topology changed during the archived run (an adapted or a
        redistributed mesh) has other counts than the mesh a restart builds. Reading the fields would then fail
        on a shape or, with global arrays, read the wrong rows. Not collective (metadata only); None when the
        archive does not say (no such collection, another number of ranks, which field_dataset reports, or
        steps that do not line up with the archived times).
        """
        domain = self.load_archived_domain()
        if domain is None:
            return None
        collections = [c for c in archive_collections(domain) if c.get("name") == "Mesh " + name]
        if not collections:
            return None
        steps = collections[0]["data"]
        if len(steps) != len(self.archived_times) or not 0 <= tCount < len(steps):
            return None
        grids = steps[tCount].get("spatial_collection", [steps[tCount]])
        if self.global_sync:
            g = getattr(mesh, "globalMesh", None)
            if g is None or len(grids) != 1:
                return None
            grid, expected = grids[0], (g.nElements_global, g.nNodes_global)
        else:
            if len(grids) != self.size:
                return None
            grid, expected = grids[self.rank], (mesh.nElements_owned, mesh.nNodes_global)
        archived = (int(grid["topology"]["data_item"]["dimensions"][0]),
                    int(grid["geometry"]["data_item"]["dimensions"][0]))
        if archived == tuple(int(n) for n in expected):
            return None
        return ("the archived mesh of step %d has %d elements and %d nodes%s (dataset %s), this run's has %d and %d"
                % (tCount, archived[0], archived[1], "" if self.global_sync else " on rank %d" % self.rank,
                   grid["topology"]["data_item"].get("data", "?"), expected[0], expected[1]))

    def frame_node_rows(self, mesh, tCount, name="Spatial_Domain"):
        """The rows of the frame's global node arrays that hold this rank's mesh nodes, or None (global_sync).

        A field is archived in the writing run's global node numbering, one row per node, and the grid's geometry
        (the node coordinates) in that same numbering. A run on another number of ranks or another partition
        numbers the same nodes differently, so reading the field through ``nodeNumbering_subdomain2global`` puts
        the values on the wrong nodes (a scrambled initial condition that the solver may fail on, intermittently,
        by platform). The rows are therefore checked against the coordinates: if the rows this partition's
        numbering names hold this rank's node coordinates the numbering is returned as it is (the same partition:
        the read costs what it did), else every node is looked up in the frame's geometry by its coordinates (the
        whole array is read, so this costs memory in proportion to the global node count, once). A node that
        is not found exactly once (a moved mesh, whose frame holds the moved coordinates) falls back to the
        numbering for the whole rank, as before this method. Not collective."""
        if not self.global_sync or not self.writesDatasets:
            return None
        try:
            domain = self.load_archived_domain()
            collections = [c for c in archive_collections(domain) if c.get("name") == "Mesh " + name]
            grids = collections[0]["data"][tCount].get("spatial_collection", [collections[0]["data"][tCount]])
            ref = grids[0]["geometry"]["data_item"]["data"]
            geometry = self.hdfFile["/" + ref.split(":/", 1)[1]]
        except (AttributeError, IndexError, KeyError, TypeError):
            return None
        g = mesh.globalMesh
        numbering = numpy.asarray(g.nodeNumbering_subdomain2global)
        x = numpy.asarray(mesh.nodeArray)
        if geometry.shape != (g.nNodes_global, 3) or len(numbering) != len(x):
            return None
        order = numpy.argsort(numbering)
        rows = geometry[numbering[order].tolist()]
        if numpy.array_equal(rows, x[order]):
            return numbering
        frame = numpy.ascontiguousarray(geometry[:], dtype=float)
        key = lambda a: numpy.ascontiguousarray(numpy.asarray(a, dtype=float) + 0.0).view(numpy.dtype((numpy.void, 24))).ravel()
        keys = key(frame)
        sort = numpy.argsort(keys)
        sk = keys[sort]
        mine = key(x)
        lo, hi = numpy.searchsorted(sk, mine, "left"), numpy.searchsorted(sk, mine, "right")
        if not numpy.all(hi - lo == 1):
            return numpy.asarray(numbering)
        return sort[lo]

    def mesh_step_of(self, key, tCount):
        """The step whose dataset holds ``key`` at ``tCount``, for a grid that names another writer's array
        (the spaces that reuse the spatial mesh's datasets) right after that writer's ``mesh_step``."""
        written = self.__dict__.get("_meshSteps", {}).get(key)
        return tCount if written is None else written[0]

    def array_step(self, key, tCount, arrays, force=False):
        """The step whose dataset holds the space array ``key`` at step ``tCount``, and whether to write it now.

        For the arrays a *space* derives from the mesh (the element-to-dof maps and face signs of an H(div)
        space, ...) rather than the mesh arrays that :meth:`mesh_step` follows by epoch. They are decided by what
        they hold: ``arrays`` (this rank's array, or the tuple of arrays that are written together under ``key``,
        the ones a reader needs side by side) are digested, and the group is written again, all of it, when any
        rank's digest differs from the one it was written with. A mesh that moves (same connectivity, new nodes)
        leaves the group alone, an adapted or redistributed mesh (another element-to-dof map) rewrites it, and a
        space rebuilt on a moved mesh whose face orientations flipped (an inverted element) rewrites the signs
        with the dofs they belong to, so a later step never reads signs of another mesh. ``force`` writes it
        whatever the digests say. Collective, and the answer is the same on every rank. A key this archive has
        not written yet (the first frame, or the first after a hot start) is written.
        """
        import hashlib
        h = hashlib.sha1()
        for a in arrays:
            a = numpy.ascontiguousarray(a)
            h.update(("%s%s" % (a.dtype.str, a.shape)).encode())
            h.update(a.reshape(-1).view(numpy.uint8))
        digest = h.digest()
        steps = self.__dict__.setdefault("_meshSteps", {})
        written = steps.get(key)
        changed = int(force or written is None or written[1] != digest)
        if self.size > 1:
            from mpi4py import MPI
            changed = self.comm.comm.tompi4py().allreduce(changed, op=MPI.MAX)
        if changed:
            steps[key] = (tCount, digest)
            return tCount, True
        return written[0], False

    def write_topology(self, grid, topology_type, n_elements, dimensions,
                       dataset, text_stem, nodes_per_element=None, *, dtype):
        """Set the grid's topology, naming its array. Returns the data item.

        The array reference is filled in here, but the array itself is
        **not** written: mesh datasets are only created when the mesh changed
        (:meth:`mesh_step`), while the reference -- to the dataset of the step
        the array was written at -- is written on every pass. The caller
        keeps that decision, and the data preparation that goes with it,
        because it differs at every call site (element-to-node maps, DG node
        duplication, particle index ranges).

        ``dtype`` is the type of the array the reference names: the array
        itself, its dtype, or a tuple of what it is computed from (see
        :func:`xdmf_number_type`). It has no default, so a caller cannot
        describe an array without saying what it holds.
        """
        from ymf.archive import topology
        item = self._mesh_data_item(dimensions, dataset, text_stem, dtype)
        grid["topology"] = topology(topology_type, n_elements, item,
                                    nodes_per_element=nodes_per_element)
        return item

    def write_geometry(self, grid, dimensions, dataset, text_stem,
                       geometry_type="XYZ", *, dtype):
        """Set the grid's geometry, naming its array. Returns the data item.

        Same division of labour, and the same ``dtype``, as
        :meth:`write_topology`.
        """
        from ymf.archive import geometry
        item = self._mesh_data_item(dimensions, dataset, text_stem, dtype)
        grid["geometry"] = geometry(item, geometry_type=geometry_type)
        return item

    def _mesh_data_item(self, dimensions, dataset, text_stem, dtype):
        """The data item shared by :meth:`write_topology`/:meth:`write_geometry`.

        Unlike :meth:`write_field` this cannot read the dtype off the array,
        because the array often does not exist yet at this point -- the
        reference is written on every pass and the data only when the mesh
        changed. So the caller names what the array is made from.
        """
        from ymf.archive import data_item
        dtypes = dtype if isinstance(dtype, tuple) else (dtype,)
        kind = xdmf_number_type(*dtypes)
        if self.writesDatasets:
            self._aliasEarlierStep(dataset, self.__dict__.get("_gridStep"))
            reference = {"data": "{0:s}:/{1:s}".format(self.hdfFilename, dataset)}
        else:
            reference = {"include": "./{0:s}/{1:s}.txt".format(self.textDataDir,
                                                               text_stem)}
        return data_item([int(d) for d in dimensions],
                         data_type=kind["DataType"],
                         precision=int(kind["Precision"]), **reference)

def archive_collections(domain):
    """A domain's spaces as ``[{"name", "data": [step, ...]}]``, in either format.

    ymf's archive format 1 holds one time collection per space
    (``time_collections``); format 2 holds one list of instants with the
    spaces inside each (``times``). Readers that think one space at a time
    use this and work with a ymf of either kind. A format 1 domain is
    returned as it is; a format 2 one is turned into the same shape, the
    grids shared, not copied. Spaces come out in the order they first
    appear.
    """
    if not domain:
        return []
    if "times" not in domain:
        return domain.get("time_collections", [])
    order, steps = [], {}
    for instant in domain["times"]:
        for name, space in instant["spaces"].items():
            if name not in steps:
                order.append(name)
                steps[name] = []
            steps[name].append(dict(space, time=instant["time"]))
    return [{"name": name, "data": steps[name]} for name in order]


def readArchiveDomain(filename, dataDir='.'):
    """The ymf domain of an existing archive, read from its HDF5 file.

    For tools that hold a filename rather than a live archive object. The
    ``.h5`` is self-describing -- it carries the metadata format version,
    the time-collection names and whether the run wrote global arrays or
    one grid per subdomain -- so no ``.xmf`` or ``.ymf`` sidecar is needed
    and no flags have to be supplied.

    That is what makes the sidecars recoverable: an archive whose ``.ymf``
    or ``.xmf`` was lost or truncated can be rebuilt from the ``.h5``
    alone.
    """
    import h5py

    base = os.path.join(dataDir, filename)
    hdfFilename = filename + ".h5"
    if not os.path.exists(base + ".h5") and os.path.exists(base + "_p0.h5"):
        #per-rank files with a global document: master's file holds the
        #gathered grids of every rank. With a per-rank document it holds
        #rank 0's subdomain only, so it cannot stand for the archive.
        with h5py.File(base + "_p0.h5", "r") as hdfFile:
            document = hdfFile.attrs.get(AR_base.DOCUMENT_ATTR)
        if isinstance(document, bytes):
            document = document.decode("utf-8")
        if document == "per-rank" and os.path.exists(base + "_p1.h5"):
            raise ValueError(
                "%s_p<rank>.h5 is a per-rank archive with one document per rank: "
                "%s_p0.h5 describes rank 0's subdomain only, and no file holds the "
                "whole domain; read each rank's file on its own" % (base, base))
        base, hdfFilename = base + "_p0", filename + "_p0.h5"
    archive = AR_base.__new__(AR_base)
    archive.hdfFilename = hdfFilename
    archive.global_sync = True          # overridden by the recorded value
    archive.archived_domain = None
    archive._liveYmfStarted = False
    archive._liveYmfWarned = False
    with h5py.File(base + ".h5", "r") as hdfFile:
        archive.hdfFile = hdfFile
        domain = archive.assemble_domain()
    archive.hdfFile = None
    return domain


XdmfArchive=AR_base

########################################################################
#writers for the function spaces whose nodes are not the mesh's own
class XdmfWriter(object):
    """
    collect functionality for writing data to the archive

    Writer is supposed to keep track of grid collection (temporal collection)

    as well as current grid under grid collection where data belong,
    since data are associated with a grid of specific type
    (e.g., P1 Lagrange, P2 Lagrange, elementQuadrature dictionary, ...)

    Each ``writeMeshXdmf_*`` method describes one space's mesh as a ymf
    grid dict through the archive's builders (``write_grid``,
    ``write_topology``, ``write_geometry``) and writes the arrays behind it
    when the mesh changed (``AR_base.mesh_step``; ``init`` or ``meshChanged``
    force it); the ``write*Xdmf_*`` methods attach fields
    to the current grid through ``write_field``. The names survive from
    when these methods built XDMF elements; what they build now is the
    archive's own representation, which ``ymf2xmf`` turns into XDMF.
    """
    def __init__(self,shareSingleGrid=True,arGridCollection=None,arGrid=None,arTime=None):
        self.arGridCollection = arGridCollection #collection of "grids" (at least one per time level)
        self.arGrid           = arGrid #grid in collection that data should be associated with
        self.arTime           = arTime #kept for callers that read it; the collection records the time
        self.shareSingleGrid  = shareSingleGrid

    def setGridCollectionAndGridElements(self,init,ar,arGrid,t,spaceSuffix):
        """Find or create this space's collection; returns the grid name.

        On ``init`` the collection ``Mesh<spaceSuffix>`` is created (or
        found, if another writer of the same space made it); otherwise it
        is looked up, and a writer that already holds one keeps it. With
        ``arGrid`` given -- another writer's grid for this space at this
        time -- that grid becomes the current one, so a second component
        attaches its fields to the grid the first one built.
        """
        found = ar.domain.collection("Mesh"+spaceSuffix, create=init)
        if found is not None:
            self.arGridCollection = found
        assert self.arGridCollection is not None, \
            "no collection Mesh%s in the archive; it is created on init" % (spaceSuffix,)
        if arGrid is not None:
            self.arGrid = arGrid
        return "Grid"+spaceSuffix

    def _needsGrid(self, t):
        """Whether this space still lacks a grid for time ``t``.

        The first writer of a step builds the grid; the others at the same
        time reuse it. Replaces the comparison of the current grid's
        ``<Time>`` with ``"{0:e}".format(t)`` that every writer made.
        """
        if self.arGridCollection.is_current(t):
            self.arGrid = self.arGridCollection.grid
            return False
        return True

    def writeMeshXdmf_elementQuadrature(self,ar,mesh,spaceDim,x,t=0.0,
                                       init=False,meshChanged=False,arGrid=None,tCount=0):
        return self.writeMeshXdmf_quadraturePoints(ar,mesh,spaceDim,x,t=t,quadratureType="q",
                                                   init=init,meshChanged=meshChanged,arGrid=arGrid,tCount=tCount)
    def writeMeshXdmf_elementBoundaryQuadrature(self,ar,mesh,spaceDim,x,t=0.0,
                                                init=False,meshChanged=False,arGrid=None,tCount=0):
        return self.writeMeshXdmf_quadraturePoints(ar,mesh,spaceDim,x,t=t,quadratureType="ebq_global",
                                                   init=init,meshChanged=meshChanged,arGrid=arGrid,tCount=tCount)
    def writeMeshXdmf_exteriorElementBoundaryQuadrature(self,ar,mesh,spaceDim,x,t=0.0,
                                                        init=False,meshChanged=False,arGrid=None,tCount=0):
        return self.writeMeshXdmf_quadraturePoints(ar,mesh,spaceDim,x,t=t,quadratureType="ebqe",
                                                   init=init,meshChanged=meshChanged,arGrid=arGrid,tCount=tCount)

    def writeScalarXdmf_elementQuadrature(self,ar,u,name,tCount=0,init=True):
        qualifiedName = name.replace(' ','_')+"_elementQuadrature"
        return self.writeScalarXdmf_quadrature(ar,u,qualifiedName,tCount=tCount,init=init)
    def writeVectorXdmf_elementQuadrature(self,ar,u,name,tCount=0,init=True):
        qualifiedName = name.replace(' ','_')+"_elementQuadrature"
        return self.writeVectorXdmf_quadrature(ar,u,qualifiedName,tCount=tCount,init=init)
    def writeTensorXdmf_elementQuadrature(self,ar,u,name,tCount=0,init=True):
        qualifiedName = name.replace(' ','_')+"_elementQuadrature"
        return self.writeTensorXdmf_quadrature(ar,u,qualifiedName,tCount=tCount,init=init)
    #
    def writeScalarXdmf_elementBoundaryQuadrature(self,ar,u,name,tCount=0,init=True):
        qualifiedName = name.replace(' ','_')+"_elementBoundaryQuadrature"
        return self.writeScalarXdmf_quadrature(ar,u,qualifiedName,tCount=tCount,init=init)
    def writeVectorXdmf_elementBoundaryQuadrature(self,ar,u,name,tCount=0,init=True):
        qualifiedName = name.replace(' ','_')+"_elementBoundaryQuadrature"
        return self.writeVectorXdmf_quadrature(ar,u,qualifiedName,tCount=tCount,init=init)
    def writeTensorXdmf_elementBoundaryQuadrature(self,ar,u,name,tCount=0,init=True):
        qualifiedName = name.replace(' ','_')+"_elementBoundaryQuadrature"
        return self.writeTensorXdmf_quadrature(ar,u,qualifiedName,tCount=tCount,init=init)
    #
    def writeScalarXdmf_exteriorElementBoundaryQuadrature(self,ar,u,name,tCount=0,init=True):
        qualifiedName = name.replace(' ','_')+"_exteriorElementBoundaryQuadrature"
        return self.writeScalarXdmf_quadrature(ar,u,qualifiedName,tCount=tCount,init=init)
    def writeVectorXdmf_exteriorElementBoundaryQuadrature(self,ar,u,name,tCount=0,init=True):
        qualifiedName = name.replace(' ','_')+"_exteriorElementBoundaryQuadrature"
        return self.writeVectorXdmf_quadrature(ar,u,qualifiedName,tCount=tCount,init=init)
    def writeTensorXdmf_exteriorElementBoundaryQuadrature(self,ar,u,name,tCount=0,init=True):
        qualifiedName = name.replace(' ','_')+"_exteriorElementBoundaryQuadrature"
        return self.writeTensorXdmf_quadrature(ar,u,qualifiedName,tCount=tCount,init=init)


    def writeMeshXdmf_quadraturePoints(self,ar,mesh,spaceDim,x,t=0.0,quadratureType="q",
                                       init=False,meshChanged=False,arGrid=None,tCount=0):
        """
        write out quadrature point mesh for quadrature points that are unique to
        either elements or elementBoundaries

        quadrature type
           q  --> element
           ebq_global --> element boundary
           ebqe       --> exterior element boundary
        """
        if quadratureType == "q":
            spaceSuffix = "_elementQuadrature"
        elif quadratureType == "ebq_global":
            spaceSuffix = "_elementBoundaryQuadrature"
        elif quadratureType == "ebqe":
            spaceSuffix = "_exteriorElementBoundaryQuadrature"
        else:
            raise RuntimeError("quadratureType = %s not recognized" % quadratureType)

        #write out basic geometry if not already done?
        mesh.writeMeshXdmf(ar,"Spatial_Domain",t,init,meshChanged,tCount=tCount)
        #now try to write out a mesh that is a collection of points per element

        gridName = self.setGridCollectionAndGridElements(init,ar,arGrid,t,spaceSuffix)

        assert len(x.shape) == 3 #make sure have right type of dictionary
        self.mesh = mesh
        if self._needsGrid(t):
            #the space's mesh arrays: written when the mesh changed, else the step they were written at
            meshStep, writeMesh = ar.mesh_step('mesh'+spaceSuffix, tCount, mesh, init or meshChanged)
            Xdmf_NodesPerElement = x.shape[1]
            if ar.global_sync:
                assert ar.writesDatasets, "global_sync not supported with text  heavy data"
                Xdmf_NumberOfElements= mesh.globalMesh.nElements_global
                elements_dataset = 'elements'+spaceSuffix+str(meshStep)
                nodes_dataset    = 'nodes'+spaceSuffix+str(meshStep)
            else:
                Xdmf_NumberOfElements= x.shape[0]
                elements_dataset = 'elements'+str(ar.rank)+spaceSuffix+str(meshStep)
                nodes_dataset    = 'nodes'+str(ar.rank)+spaceSuffix+str(meshStep)
            Xdmf_NodesGlobal     = Xdmf_NumberOfElements*Xdmf_NodesPerElement
            elements_stem = 'elements'+spaceSuffix+str(meshStep)
            nodes_stem    = 'nodes'+spaceSuffix+str(meshStep)

            self.arGrid = ar.write_grid(self.arGridCollection, gridName, t, tCount)
            ar.write_topology(self.arGrid, "Polyvertex", Xdmf_NumberOfElements,
                              [Xdmf_NumberOfElements, Xdmf_NodesPerElement],
                              elements_dataset, elements_stem,
                              nodes_per_element=Xdmf_NodesPerElement,
                              dtype=GENERATED_INDEX_DTYPE)
            ar.write_geometry(self.arGrid, [Xdmf_NodesGlobal, 3],
                              nodes_dataset, nodes_stem, dtype=x)
            if writeMesh:
                if ar.global_sync:
                    q_l2g = numpy.arange(mesh.globalMesh.elementOffsets_subdomain_owned[ar.rank]*Xdmf_NodesPerElement,
                                         mesh.globalMesh.elementOffsets_subdomain_owned[ar.rank+1]*Xdmf_NodesPerElement,
                                         dtype=GENERATED_INDEX_DTYPE).reshape((mesh.nElements_owned,Xdmf_NodesPerElement))
                    ar.create_dataset_sync(elements_dataset,
                                           offsets=mesh.globalMesh.elementOffsets_subdomain_owned,
                                           data = q_l2g)
                    ar.create_dataset_sync(nodes_dataset,
                                           offsets=mesh.globalMesh.elementOffsets_subdomain_owned*Xdmf_NodesPerElement,
                                           data = x[:mesh.nElements_owned].reshape((mesh.nElements_owned*Xdmf_NodesPerElement,3)))
                else:
                    q_l2g = numpy.arange(Xdmf_NumberOfElements*Xdmf_NodesPerElement,dtype=GENERATED_INDEX_DTYPE).reshape((Xdmf_NumberOfElements,Xdmf_NodesPerElement))
                    if ar.writesDatasets:
                        ar.create_dataset_async(elements_dataset, data = q_l2g)
                        ar.create_dataset_async(nodes_dataset, data = x.flat[:])
                    else:
                        numpy.savetxt(ar.textDataDir+"/"+elements_stem+".txt",q_l2g,fmt='%d')
                        numpy.savetxt(ar.textDataDir+"/"+nodes_stem+".txt",x.flat[:])
        return self.arGrid
    #def
    def writeScalarXdmf_quadrature(self,ar,u,name,tCount=0,init=True):
        assert len(u.shape) == 2
        if ar.global_sync:
            #the DataItem covers every element's quadrature points globally;
            #this rank contributes only the elements it owns
            n_owned = self.mesh.nElements_owned
            ar.write_field(self.arGrid, name, u, tCount,
                           dimensions=[self.mesh.globalMesh.nElements_global*u.shape[1]],
                           sync_offsets=self.mesh.globalMesh.elementOffsets_subdomain_owned*u.shape[1],
                           sync_data=u[:n_owned].reshape((n_owned*u.shape[1],)))
        else:
            ar.write_field(self.arGrid, name, u.flat[:], tCount,
                           dimensions=[u.shape[0]*u.shape[1]])

    def writeVectorXdmf_quadrature(self,ar,u,name,tCount=0,init=True):
        assert len(u.shape) == 3
        #XDMF vectors are 3-component because the points are 3D, so the
        #components the field doesn't have stay zero
        Xdmf_StorageDim = 3
        Xdmf_NumberOfComponents = u.shape[2]
        if ar.global_sync:
            n_owned = self.mesh.nElements_owned
            n_local = n_owned*u.shape[1]
            tmp = numpy.zeros((n_local,Xdmf_StorageDim),'d')
            tmp[:,:Xdmf_NumberOfComponents] = numpy.reshape(
                u[:n_owned].flat,(n_local,Xdmf_NumberOfComponents))
            ar.write_field(self.arGrid, name, tmp, tCount, rank="Vector",
                           dimensions=[self.mesh.globalMesh.nElements_global*u.shape[1],
                                       Xdmf_StorageDim],
                           sync_offsets=self.mesh.globalMesh.elementOffsets_subdomain_owned*u.shape[1],
                           sync_data=tmp)
        else:
            Xdmf_NodesGlobal = u.shape[0]*u.shape[1]
            tmp = numpy.zeros((Xdmf_NodesGlobal,Xdmf_StorageDim),'d')
            tmp[:,:Xdmf_NumberOfComponents] = numpy.reshape(
                u.flat,(Xdmf_NodesGlobal,Xdmf_NumberOfComponents))
            ar.write_field(self.arGrid, name, tmp, tCount, rank="Vector",
                           dimensions=[Xdmf_NodesGlobal,Xdmf_StorageDim])

    def writeTensorXdmf_quadrature(self,ar,u,name,tCount=0,init=True):
        """
        TODO make faster tmp creation
        """
        assert len(u.shape) == 4
        #XDMF tensors are 9-component; a 2x2 tensor occupies the leading
        #corner of a 3x3 and the rest stays zero
        Xdmf_NumberOfComponents = u.shape[2]*u.shape[3]

        def pack(rows, source):
            tmp = numpy.zeros((rows,9),'d')
            for k in range(rows):
                for i in range(u.shape[2]):
                    for j in range(u.shape[3]):
                        tmp.flat[k*9 + i*3 + j] = source.flat[
                            k*Xdmf_NumberOfComponents + i*u.shape[2] + j]
            return tmp

        if ar.global_sync:
            #sized by the elements this rank owns, matching
            #writeVectorXdmf_quadrature. The previous version sized tmp by
            #the *global* element count while reading from the local array,
            #which indexes past the end of u.
            n_owned = self.mesh.nElements_owned
            tmp = pack(n_owned*u.shape[1], u[:n_owned])
            ar.write_field(self.arGrid, name, tmp, tCount, rank="Tensor",
                           dimensions=[self.mesh.globalMesh.nElements_global*u.shape[1],9],
                           #.globalMesh was missing here; every other call
                           #site in this file reads the offsets off the
                           #global mesh, and a subdomain mesh has no such
                           #attribute
                           sync_offsets=self.mesh.globalMesh.elementOffsets_subdomain_owned*u.shape[1]*9,
                           sync_data=tmp)
        else:
            Xdmf_NodesGlobal = u.shape[0]*u.shape[1]
            tmp = pack(Xdmf_NodesGlobal, u)
            ar.write_field(self.arGrid, name, tmp, tCount, rank="Tensor",
                           dimensions=[Xdmf_NodesGlobal,9])


    def writeMeshXdmf_DGP1Lagrange(self,ar,name,mesh,spaceDim,dofMap,CGDOFMap,t=0.0,
                                   init=False,meshChanged=False,arGrid=None,tCount=0):
        """
        TODO Not tested yet
        """
        comm = Comm.get()
        #assert False, "Not tested"
        #write out basic geometry if not already done?
        mesh.writeMeshXdmf(ar,"Spatial_Domain",t,init,meshChanged,tCount=tCount)
        #now try to write out a mesh that matches DG P1 layout

        spaceSuffix = "_dgp1_Lagrange"
        gridName = self.setGridCollectionAndGridElements(init,ar,arGrid,t,spaceSuffix)

        if self._needsGrid(t):
            #the space's mesh arrays: written when the mesh changed, else the step they were written at
            meshStep, writeMesh = ar.mesh_step('mesh'+spaceSuffix, tCount, mesh, init or meshChanged)
            if spaceDim == 1:
                Xdmf_ElementTopology = "Polyline"
            elif spaceDim == 2:
                Xdmf_ElementTopology = "Triangle"
            elif spaceDim == 3:
                Xdmf_ElementTopology = "Tetrahedron"
            if ar.global_sync:
                assert ar.writesDatasets, "Global sync  not implemented for text heavy data"
                n_elements       = mesh.globalMesh.nElements_global
                elements_dims    = [n_elements, mesh.nNodes_element]
                nodes_dims       = [dofMap.nDOF_all_processes, 3]
                elements_dataset = 'elements'+spaceSuffix+str(meshStep)
                nodes_dataset    = 'nodes'+spaceSuffix+str(meshStep)
                elements_dtype   = (dofMap.dof_offsets_subdomain_owned, dofMap.l2g)
            else:
                n_elements       = mesh.nElements_global
                elements_dims    = [n_elements, mesh.nNodes_element]
                nodes_dims       = [dofMap.nDOF, 3]
                elements_dataset = 'elements'+str(ar.rank)+spaceSuffix+str(meshStep)
                nodes_dataset    = 'nodes'+str(ar.rank)+spaceSuffix+str(meshStep)
                elements_dtype   = dofMap.l2g
            elements_stem = 'elements'+spaceSuffix+str(meshStep)
            nodes_stem    = 'nodes'+spaceSuffix+str(meshStep)

            self.arGrid = ar.write_grid(self.arGridCollection, gridName, t, tCount)
            ar.write_topology(self.arGrid, Xdmf_ElementTopology, n_elements,
                              elements_dims, elements_dataset, elements_stem,
                              dtype=elements_dtype)
            ar.write_geometry(self.arGrid, nodes_dims, nodes_dataset, nodes_stem,
                              dtype=mesh.nodeArray)
            if writeMesh:
                if ar.global_sync:
                    nElements_owned = (mesh.globalMesh.elementOffsets_subdomain_owned[ar.rank+1]
                                       -mesh.globalMesh.elementOffsets_subdomain_owned[ar.rank])
                    #this will fail if elements_dgp1 already exists
                    ar.create_dataset_sync(elements_dataset,
                                           offsets = mesh.globalMesh.elementOffsets_subdomain_owned,
                                           data = dofMap.dof_offsets_subdomain_owned[ar.rank]+dofMap.l2g[:nElements_owned])
                    dgnodes = numpy.zeros((dofMap.dof_offsets_subdomain_owned[ar.rank+1]-dofMap.dof_offsets_subdomain_owned[ar.rank],3),mesh.nodeArray.dtype)
                    for eN in range(nElements_owned):
                        for nN in range(mesh.nNodes_element):
                            dgnodes[dofMap.l2g[eN,nN],:]=mesh.nodeArray[mesh.elementNodesArray[eN,nN]]
                    ar.create_dataset_sync(nodes_dataset,
                                           offsets=dofMap.dof_offsets_subdomain_owned,
                                           data = dgnodes)
                else:
                    dgnodes = numpy.zeros((dofMap.nDOF,3),mesh.nodeArray.dtype)
                    for eN in range(mesh.nElements_global):
                        for nN in range(mesh.nNodes_element):
                            dgnodes[dofMap.l2g[eN,nN],:]=mesh.nodeArray[mesh.elementNodesArray[eN,nN]]
                    if ar.writesDatasets:
                        #this will fail if elements_dgp1 already exists
                        ar.create_dataset_async(elements_dataset, data = dofMap.l2g)
                        ar.create_dataset_async(nodes_dataset, data = dgnodes)
                    else:
                        numpy.savetxt(ar.textDataDir+"/"+elements_stem+".txt",dofMap.l2g,fmt='%d')
                        numpy.savetxt(ar.textDataDir+"/"+nodes_stem+".txt",dgnodes)
        return self.arGrid
    #def
    def writeMeshXdmf_DGP2Lagrange(self,ar,name,mesh,spaceDim,dofMap,CGDOFMap,t=0.0,
                                   init=False,meshChanged=False,arGrid=None,tCount=0):
        #write out basic geometry if not already done?
        mesh.writeMeshXdmf(ar,"Spatial_Domain",t,init,meshChanged,tCount=tCount)
        #now try to write out a mesh that matches DG P1 layout
        #first duplicate geometry points etc then try to save space
        spaceSuffix = "_dgp2_Lagrange"
        gridName = self.setGridCollectionAndGridElements(init,ar,arGrid,t,spaceSuffix)

        if self._needsGrid(t):
            #the space's mesh arrays: written when the mesh changed, else the step they were written at
            meshStep, writeMesh = ar.mesh_step('mesh'+spaceSuffix, tCount, mesh, init or meshChanged)
            if spaceDim == 1:
                Xdmf_ElementTopology = "Edge_3"
            elif spaceDim == 2:
                Xdmf_ElementTopology = "Tri_6"
            elif spaceDim == 3:
                Xdmf_ElementTopology = "Tet_10"
            if ar.global_sync:
                assert ar.writesDatasets, "global_sync not implemented for  text heavy data"
                n_elements       = mesh.globalMesh.nElements_global
                elements_dims    = [n_elements, dofMap.l2g.shape[-1]]
                nodes_dims       = [dofMap.nDOF_all_processes, 3]
                elements_dataset = 'elements'+spaceSuffix+str(meshStep)
                nodes_dataset    = 'nodes'+spaceSuffix+str(meshStep)
                elements_dtype   = (dofMap.dof_offsets_subdomain_owned, dofMap.l2g)
            else:
                n_elements       = mesh.nElements_global
                elements_dims    = list(dofMap.l2g.shape)
                nodes_dims       = [dofMap.nDOF, 3]
                elements_dataset = 'elements'+str(ar.rank)+spaceSuffix+str(meshStep)
                nodes_dataset    = 'nodes'+str(ar.rank)+spaceSuffix+str(meshStep)
                elements_dtype   = dofMap.l2g
            elements_stem = 'elements'+spaceSuffix+str(meshStep)
            nodes_stem    = 'nodes'+spaceSuffix+str(meshStep)

            self.arGrid = ar.write_grid(self.arGridCollection, gridName, t, tCount)
            ar.write_topology(self.arGrid, Xdmf_ElementTopology, n_elements,
                              elements_dims, elements_dataset, elements_stem,
                              dtype=elements_dtype)
            ar.write_geometry(self.arGrid, nodes_dims, nodes_dataset, nodes_stem,
                              dtype=CGDOFMap.lagrangeNodesArray)
            if writeMesh:
                if ar.global_sync:
                    nElements_owned = (mesh.globalMesh.elementOffsets_subdomain_owned[ar.rank+1]
                                       -mesh.globalMesh.elementOffsets_subdomain_owned[ar.rank])
                    ar.create_dataset_sync(elements_dataset,
                                           offsets = mesh.globalMesh.elementOffsets_subdomain_owned,
                                           data = dofMap.dof_offsets_subdomain_owned[ar.rank]+dofMap.l2g[:nElements_owned])
                    dgnodes = numpy.zeros((dofMap.dof_offsets_subdomain_owned[ar.rank+1]-dofMap.dof_offsets_subdomain_owned[ar.rank],3),CGDOFMap.lagrangeNodesArray.dtype)
                    for eN in range(nElements_owned):
                        for i in range(dofMap.l2g.shape[1]):
                            #lagrange nodes hold all nodes
                            dgnodes[dofMap.l2g[eN,i],:]= CGDOFMap.lagrangeNodesArray[CGDOFMap.l2g[eN,i],:]
                    ar.create_dataset_sync(nodes_dataset,
                                           offsets = dofMap.dof_offsets_subdomain_owned,
                                           data = dgnodes)
                else:
                    dgnodes = numpy.zeros((dofMap.nDOF,3),CGDOFMap.lagrangeNodesArray.dtype)
                    for eN in range(mesh.nElements_global):
                        for i in range(dofMap.l2g.shape[1]):
                            dgnodes[dofMap.l2g[eN,i],:]= CGDOFMap.lagrangeNodesArray[CGDOFMap.l2g[eN,i],:]
                    if ar.writesDatasets:
                        ar.create_dataset_async(elements_dataset, data = dofMap.l2g)
                        ar.create_dataset_async(nodes_dataset, data = dgnodes)
                    else:
                        numpy.savetxt(ar.textDataDir+"/"+elements_stem+".txt",dofMap.l2g,fmt='%d')
                        numpy.savetxt(ar.textDataDir+"/"+nodes_stem+".txt",dgnodes)
        return self.arGrid

    def writeMeshXdmf_C0P2Lagrange(self,ar,name,mesh,spaceDim,dofMap,t=0.0,
                                   init=False,meshChanged=False,arGrid=None,tCount=0):
        """
        TODO: test new lagrangeNodes convention for 2d,3d
        """
        #write out basic geometry if not already done?
        mesh.writeMeshXdmf(ar,"Spatial_Domain",t,init,meshChanged,tCount=tCount)
        spaceSuffix = "_c0p2_Lagrange"
        gridName = self.setGridCollectionAndGridElements(init,ar,arGrid,t,spaceSuffix)
        if self._needsGrid(t):
            #the space's mesh arrays: written when the mesh changed, else the step they were written at
            meshStep, writeMesh = ar.mesh_step('mesh'+spaceSuffix, tCount, mesh, init or meshChanged)
            if spaceDim == 1:
                Xdmf_ElementTopology = "Edge_3"
            elif spaceDim == 2:
                Xdmf_ElementTopology = "Tri_6"
            elif spaceDim == 3:
                Xdmf_ElementTopology = "Tet_10"
            lagrangeNodesArray = dofMap.lagrangeNodesArray

            #the synchronized case describes the assembled global arrays and
            #names its datasets without a rank; the per-rank case describes
            #this subdomain and carries the rank in the dataset name. Sidecar
            #names omit the rank in both.
            if ar.global_sync:
                n_elements       = mesh.globalMesh.nElements_global
                elements_dims    = [n_elements, dofMap.l2g.shape[-1]]
                nodes_dims       = [dofMap.nDOF_all_processes, 3]
                elements_dataset = 'elements'+spaceSuffix+str(meshStep)
                nodes_dataset    = 'nodes'+spaceSuffix+str(meshStep)
            else:
                n_elements       = mesh.nElements_global
                elements_dims    = list(dofMap.l2g.shape)
                nodes_dims       = [dofMap.nDOF, 3]
                elements_dataset = 'elements'+str(ar.rank)+spaceSuffix+str(meshStep)
                nodes_dataset    = 'nodes'+str(ar.rank)+spaceSuffix+str(meshStep)
            elements_stem = 'elements'+spaceSuffix+str(meshStep)
            nodes_stem    = 'nodes'+spaceSuffix+str(meshStep)

            self.arGrid = ar.write_grid(self.arGridCollection, gridName, t, tCount)
            ar.write_topology(self.arGrid, Xdmf_ElementTopology, n_elements,
                              elements_dims, elements_dataset, elements_stem,
                              dtype=(dofMap.subdomain2global if ar.global_sync
                                     else dofMap.l2g))
            ar.write_geometry(self.arGrid, nodes_dims,
                              nodes_dataset, nodes_stem,
                              dtype=lagrangeNodesArray)

            if not ar.writesDatasets:
                assert not ar.global_sync, \
                    "global_sync is not implemented for text heavy data"
                if writeMesh:
                    numpy.savetxt(ar.textDataDir+"/"+elements_stem+".txt",
                                  dofMap.l2g,fmt='%d')
                    numpy.savetxt(ar.textDataDir+"/"+nodes_stem+".txt",
                                  lagrangeNodesArray)
                return self.arGrid

            if spaceDim == 3:
                #proteus stores 3d dof as
                #|n0,n1,n2,n3|(n0,n1),(n1,n2),(n2,n3)|(n0,n2),(n1,n3)|(n0,n3)|
                #xdmf wants them as
                #|n0,n1,n2,n3|(n0,n1),(n1,n2),(n0,n2) (n0,n3),(n1,n3) (n2,n3)|
                import copy
                element_nodes = copy.deepcopy(dofMap.l2g)
                for eN in range(mesh.nElements_global):
                    element_nodes[eN,4+2] = dofMap.l2g[eN,4+3]
                    element_nodes[eN,4+3] = dofMap.l2g[eN,4+5]
                    element_nodes[eN,4+5] = dofMap.l2g[eN,4+2]
            else:
                element_nodes = dofMap.l2g

            #references were written above on every pass; the arrays only when
            #the mesh actually changed
            if writeMesh:
                if ar.global_sync:
                    owned = dofMap.dof_offsets_subdomain_owned
                    ar.create_dataset_sync(elements_dataset,
                                           offsets = mesh.globalMesh.elementOffsets_subdomain_owned,
                                           data = dofMap.subdomain2global[element_nodes[:mesh.nElements_owned]])
                    ar.create_dataset_sync(nodes_dataset,
                                           offsets = owned,
                                           data = lagrangeNodesArray[:owned[ar.rank+1]-owned[ar.rank]])
                else:
                    ar.create_dataset_async(elements_dataset, data = element_nodes)
                    ar.create_dataset_async(nodes_dataset, data = lagrangeNodesArray)
        return self.arGrid

    def writeMeshXdmf_C0Q2Lagrange(self,ar,name,mesh,spaceDim,dofMap,t=0.0,init=False,meshChanged=False,arGrid=None,tCount=0):
        """
        TODO: test new lagrangeNodes convention for 2d,3d
        """
        #write out basic geometry if not already done?
        #mesh.writeMeshXdmf(ar,"Spatial_Domain",t,init,meshChanged,tCount=tCount)
        spaceSuffix = "_c0q2_Lagrange"
        gridName = self.setGridCollectionAndGridElements(init,ar,arGrid,t,spaceSuffix)
        if self._needsGrid(t):
            #the space's mesh arrays: written when the mesh changed, else the step they were written at
            meshStep, writeMesh = ar.mesh_step('mesh'+spaceSuffix, tCount, mesh, init or meshChanged)
            if spaceDim == 1:
                print("No writeMeshXdmf_C0Q2Lagrange for 1D")
                return 0
            elif spaceDim == 2:
                Xdmf_ElementTopology = "Quadrilateral"
                e2s=[ [0,4,8,7], [7,8,6,3],  [4,1,5,8], [8,5,2,6] ]
                nsubelements=4

                l2g = numpy.zeros((4*mesh.nElements_global,4),dofMap.l2g.dtype)
                for eN in range(mesh.nElements_global):
                    dofs=dofMap.l2g[eN,:]
                    for i in range(4): #loop over subelements
                        for j in range(4): # loop over nodes of subelements
                            l2g[4*eN+i,j] = dofs[e2s[i][j]]
            elif spaceDim == 3:
                Xdmf_ElementTopology = "Hexahedron"

                e2s=[[0,8,20,11,12,21,26,24], [8,1,9,20,21,13,22,26], [11,20,10,3,24,26,23,15], [20,9,2,10,26,22,14,23],
                     [12,21,26,24,4,16,25,19], [21,13,22,26,16,5,17,25], [24,26,23,15,19,25,18,7], [26,22,14,23,25,17,6,18] ]

                l2g = numpy.zeros((8*mesh.nElements_global,8),dofMap.l2g.dtype)
                nsubelements=8
                for eN in range(mesh.nElements_global):
                    dofs=dofMap.l2g[eN,:]
                    for i in range(8): #loop over subelements
                        for j in range(8): # loop over nodes of subelement
                            l2g[8*eN+i,j] = dofs[e2s[i][j]]
            lagrangeNodesArray = dofMap.lagrangeNodesArray
            if ar.global_sync:
                assert ar.writesDatasets, "not implemented  for text heavy data"
                n_elements       = mesh.globalMesh.nElements_global*nsubelements
                elements_dims    = [n_elements, l2g.shape[-1]]
                nodes_dims       = [dofMap.nDOF_all_processes, lagrangeNodesArray.shape[-1]]
                elements_dataset = 'elements'+spaceSuffix+str(meshStep)
                nodes_dataset    = 'nodes'+spaceSuffix+str(meshStep)
                elements_dtype   = dofMap.subdomain2global
            else:
                n_elements       = l2g.shape[0]
                elements_dims    = list(l2g.shape)
                nodes_dims       = list(lagrangeNodesArray.shape)
                elements_dataset = 'elements'+str(ar.rank)+spaceSuffix+str(meshStep)
                nodes_dataset    = 'nodes'+str(ar.rank)+spaceSuffix+str(meshStep)
                elements_dtype   = l2g
            elements_stem = 'elements'+spaceSuffix+str(meshStep)
            nodes_stem    = 'nodes'+spaceSuffix+str(meshStep)

            self.arGrid = ar.write_grid(self.arGridCollection, gridName, t, tCount)
            ar.write_topology(self.arGrid, Xdmf_ElementTopology, n_elements,
                              elements_dims, elements_dataset, elements_stem,
                              dtype=elements_dtype)
            ar.write_geometry(self.arGrid, nodes_dims, nodes_dataset, nodes_stem,
                              dtype=lagrangeNodesArray)
            if writeMesh:
                if ar.global_sync:
                    ar.create_dataset_sync(elements_dataset,
                                           offsets = [x*nsubelements for x in mesh.globalMesh.elementOffsets_subdomain_owned],
                                           data = dofMap.subdomain2global[l2g[:mesh.nElements_owned*nsubelements]])
                    ar.create_dataset_sync(nodes_dataset,
                                           offsets = dofMap.dof_offsets_subdomain_owned,
                                           data = lagrangeNodesArray[:dofMap.dof_offsets_subdomain_owned[ar.rank+1]-dofMap.dof_offsets_subdomain_owned[ar.rank]])
                elif ar.writesDatasets:
                    ar.create_dataset_async(elements_dataset, data = l2g)
                    ar.create_dataset_async(nodes_dataset, data = lagrangeNodesArray)
                else:
                    numpy.savetxt(ar.textDataDir+"/"+elements_stem+".txt",l2g,fmt='%d')
                    numpy.savetxt(ar.textDataDir+"/"+nodes_stem+".txt",lagrangeNodesArray)
        return self.arGrid

    def _writeDiscontinuousVertexMesh(self,ar,gridName,mesh,spaceDim,t,tCount,
                                      spaceSuffix,init,meshChanged,
                                      nodes_every_pass=None):
        """The element-by-element vertex mesh several spaces display on.

        Each element gets its own copy of its vertices, numbered
        consecutively, so a field with one value per element vertex (a
        non-conforming P1 function written as discontinuous P1, an RT0
        velocity) can be shown. Shared by the Crouzeix-Raviart and
        lowest-order mixed writers, which differed only in dataset naming
        and in whether the nodes were rewritten on every pass. Both now
        write the arrays when the mesh changed (``Archiver.mesh_step``: the
        vertex copies follow the nodes of a moving mesh); ``nodes_every_pass``
        is accepted and ignored.
        """
        #the arrays: written when the mesh changed, else the step they were written at
        meshStep, writeMesh = ar.mesh_step('mesh'+spaceSuffix, tCount, mesh, init or meshChanged)
        if spaceDim == 1:
            Xdmf_ElementTopology = "Polyline"
        elif spaceDim == 2:
            Xdmf_ElementTopology = "Triangle"
        elif spaceDim == 3:
            Xdmf_ElementTopology = "Tetrahedron"
        Xdmf_NodesPerElement = spaceDim+1
        if ar.global_sync:
            assert ar.writesDatasets, "global_sync not implemented for text heavy data"
            Xdmf_NumberOfElements= mesh.globalMesh.nElements_global
            elements_dataset = 'elements'+spaceSuffix+str(meshStep)
            nodes_dataset    = 'nodes'+spaceSuffix+str(meshStep)
        else:
            Xdmf_NumberOfElements= mesh.nElements_global
            elements_dataset = 'elements'+str(ar.rank)+spaceSuffix+str(meshStep)
            nodes_dataset    = 'nodes'+str(ar.rank)+spaceSuffix+str(meshStep)
        elements_stem = 'elements'+spaceSuffix+str(meshStep)
        nodes_stem    = 'nodes'+spaceSuffix+str(meshStep)

        self.arGrid = ar.write_grid(self.arGridCollection, gridName, t, tCount)
        ar.write_topology(self.arGrid, Xdmf_ElementTopology, Xdmf_NumberOfElements,
                          [Xdmf_NumberOfElements, Xdmf_NodesPerElement],
                          elements_dataset, elements_stem,
                          dtype=GENERATED_INDEX_DTYPE)
        ar.write_geometry(self.arGrid, [Xdmf_NumberOfElements*Xdmf_NodesPerElement, 3],
                          nodes_dataset, nodes_stem, dtype=mesh.nodeArray)
        if ar.global_sync:
            if writeMesh:
                #simple dg l2g mapping
                dg_l2g = numpy.arange(mesh.nElements_owned*Xdmf_NodesPerElement,dtype=GENERATED_INDEX_DTYPE).reshape((mesh.nElements_owned,Xdmf_NodesPerElement))
                ar.create_dataset_sync(elements_dataset,
                                       offsets = mesh.globalMesh.elementOffsets_subdomain_owned,
                                       data = dg_l2g)
            if writeMesh:
                dgnodes = numpy.reshape(mesh.nodeArray[mesh.elementNodesArray[:mesh.nElements_owned]],
                                        (mesh.nElements_owned*Xdmf_NodesPerElement,3))
                ar.create_dataset_sync(nodes_dataset,
                                       offsets = mesh.globalMesh.elementOffsets_subdomain_owned*Xdmf_NodesPerElement,
                                       data = dgnodes)
        elif ar.writesDatasets:
            if writeMesh:
                dg_l2g = numpy.arange(Xdmf_NumberOfElements*Xdmf_NodesPerElement,dtype=GENERATED_INDEX_DTYPE).reshape((Xdmf_NumberOfElements,Xdmf_NodesPerElement))
                ar.create_dataset_async(elements_dataset, data = dg_l2g)
            if writeMesh:
                dgnodes = numpy.reshape(mesh.nodeArray[mesh.elementNodesArray],(Xdmf_NumberOfElements*Xdmf_NodesPerElement,3))
                ar.create_dataset_async(nodes_dataset, data = dgnodes)
        elif writeMesh:
            dg_l2g = numpy.arange(Xdmf_NumberOfElements*Xdmf_NodesPerElement,dtype=GENERATED_INDEX_DTYPE).reshape((Xdmf_NumberOfElements,Xdmf_NodesPerElement))
            numpy.savetxt(ar.textDataDir+"/"+elements_stem+".txt",dg_l2g,fmt='%d')
            dgnodes = numpy.reshape(mesh.nodeArray[mesh.elementNodesArray],(Xdmf_NumberOfElements*Xdmf_NodesPerElement,3))
            numpy.savetxt(ar.textDataDir+"/"+nodes_stem+".txt",dgnodes)
        return self.arGrid

    def writeMeshXdmf_CrouzeixRaviartP1(self,ar,mesh,spaceDim,dofMap,t=0.0,
                                        init=False,meshChanged=False,arGrid=None,tCount=0):
        """
        Write out nonconforming P1 approximation
        Write out as a (discontinuous) Lagrange P1 function to make visualization easier
        and dof's as face centered data on original grid
        """
        #write out basic geometry if not already done?
        mesh.writeMeshXdmf(ar,"Spatial_Domain",t,init,meshChanged,tCount=tCount)
        #now try to write out a mesh that matches DG P1 layout

        spaceSuffix = "_ncp1_CrouzeixRaviart"
        gridName = self.setGridCollectionAndGridElements(init,ar,arGrid,t,spaceSuffix)

        if self._needsGrid(t):
            self._writeDiscontinuousVertexMesh(ar,gridName,mesh,spaceDim,t,tCount,
                                               spaceSuffix,init,meshChanged)
        return self.arGrid
    #def
    def writeFunctionXdmf_DGP1Lagrange(self,ar,u,tCount=0,init=True, dofMap=None):
        if ar.global_sync:
            assert(dofMap)
            owned = dofMap.dof_offsets_subdomain_owned
            ar.write_field(self.arGrid, u.name, u.dof, tCount,
                           dimensions=[dofMap.nDOF_all_processes],
                           sync_offsets=owned,
                           sync_data=u.dof[:owned[ar.rank+1] - owned[ar.rank]])
        else:
            #Dimensions comes from the array rather than u.nDOF_global: the
            #DataItem describes exactly what is written, and the two differ
            #when the caller passed a foreign array through the residual
            #adapter (phi_s is a vertex field, not a DOF vector of this space)
            ar.write_field(self.arGrid, u.name, u.dof, tCount)

    def writeFunctionXdmf_DGP2Lagrange(self,ar,u,tCount=0,init=True, dofMap=None):
        #this writer predates the <name>_p<rank>_t<tCount> dataset
        #convention and names its dataset <name><tCount> in both the
        #synchronized and per-rank cases. Passed explicitly so converting
        #it does not rename datasets inside existing archives.
        dataset = u.name + str(tCount)
        if ar.global_sync:
            owned = dofMap.dof_offsets_subdomain_owned
            ar.write_field(self.arGrid, u.name, u.dof, tCount,
                           dataset=dataset,
                           dimensions=[dofMap.nDOF_all_processes],
                           sync_offsets=owned,
                           sync_data=u.dof[:owned[ar.rank+1] - owned[ar.rank]])
        else:
            #Dimensions from the array, not u.nDOF_global -- see
            #writeFunctionXdmf_DGP1Lagrange
            ar.write_field(self.arGrid, u.name, u.dof, tCount,
                           dataset=dataset)

    def writeFunctionXdmf_CrouzeixRaviartP1(self,ar,u,tCount=0,init=True, dofMap=None):
        """A non-conforming P1 function, two ways.

        As a discontinuous P1 function on the element-by-element vertex
        mesh (the vertex value is the sum over the element's faces minus
        the opposite face's), which viewers can draw; and as the dofs
        themselves, face-centred on the base mesh.
        """
        mesh = u.femSpace.mesh
        Xdmf_NodesPerElement  = mesh.nNodes_element
        name = u.name.replace(' ','_')
        if ar.global_sync:
            Xdmf_NumberOfElements = mesh.globalMesh.nElements_global
            nElements_owned = (mesh.globalMesh.elementOffsets_subdomain_owned[ar.rank+1]
                               - mesh.globalMesh.elementOffsets_subdomain_owned[ar.rank])
        else:
            Xdmf_NumberOfElements = mesh.nElements_global
            nElements_owned = Xdmf_NumberOfElements
        u_tmp = numpy.zeros((nElements_owned*Xdmf_NodesPerElement,),u.dof.dtype)
        l2g = u.femSpace.dofMap.l2g
        if u.femSpace.nSpace_global == 1:
            for eN in range(nElements_owned):
                #dof associated with face id, so opposite usual C0P1 ordering here
                u_tmp[eN*Xdmf_NodesPerElement + 0] = u.dof[l2g[eN,1]]
                u_tmp[eN*Xdmf_NodesPerElement + 1] = u.dof[l2g[eN,0]]
        elif u.femSpace.nSpace_global == 2:
            for eN in range(nElements_owned):
                #assume vertex associated with face across from it
                u_tmp[eN*Xdmf_NodesPerElement + 0] = u.dof[l2g[eN,1]]
                u_tmp[eN*Xdmf_NodesPerElement + 0]+= u.dof[l2g[eN,2]]
                u_tmp[eN*Xdmf_NodesPerElement + 0]-= u.dof[l2g[eN,0]]

                u_tmp[eN*Xdmf_NodesPerElement + 1] = u.dof[l2g[eN,0]]
                u_tmp[eN*Xdmf_NodesPerElement + 1]+= u.dof[l2g[eN,2]]
                u_tmp[eN*Xdmf_NodesPerElement + 1]-= u.dof[l2g[eN,1]]

                u_tmp[eN*Xdmf_NodesPerElement + 2] = u.dof[l2g[eN,0]]
                u_tmp[eN*Xdmf_NodesPerElement + 2]+= u.dof[l2g[eN,1]]
                u_tmp[eN*Xdmf_NodesPerElement + 2]-= u.dof[l2g[eN,2]]
        else:
            for eN in range(nElements_owned):
                for i in range(Xdmf_NodesPerElement):
                    u_tmp[eN*Xdmf_NodesPerElement + i] = u.dof[l2g[eN,i]]*(1.0-float(u.femSpace.nSpace_global)) + \
                                                         sum([u.dof[l2g[eN,j]] for j in range(Xdmf_NodesPerElement) if j != i])
        #as dgp1, on this writer's grid
        if ar.global_sync:
            ar.write_field(self.arGrid, name, u_tmp, tCount,
                           dimensions=[Xdmf_NumberOfElements*Xdmf_NodesPerElement],
                           sync_offsets=mesh.globalMesh.elementOffsets_subdomain_owned*Xdmf_NodesPerElement,
                           sync_data=u_tmp)
        else:
            ar.write_field(self.arGrid, name, u_tmp, tCount)
        #as face centered dofs (true nc p1), on the mesh's grid
        grid = mesh.arGrid
        if ar.global_sync:
            owned = dofMap.dof_offsets_subdomain_owned
            ar.write_field(grid, name+"_dof", u.dof, tCount, center="Face",
                           dimensions=[dofMap.nDOF_all_processes],
                           sync_offsets=owned,
                           sync_data=u.dof[:owned[ar.rank+1] - owned[ar.rank]])
        else:
            ar.write_field(grid, name+"_dof", u.dof, tCount, center="Face",
                           dimensions=[u.nDOF_global])

    def _nodalVector(self,uList,components,n_rows=None):
        """A 3-component array from up to three dof vectors; missing components are zero."""
        u_dof = uList[components[0]].dof
        rows = slice(None) if n_rows is None else slice(0, n_rows)
        u_dof = u_dof[rows]
        if len(components) < 2:
            v_dof = numpy.zeros(u_dof.shape,dtype='d')
        else:
            v_dof = uList[components[1]].dof[rows]
        if len(components) < 3:
            w_dof = numpy.zeros(u_dof.shape,dtype='d')
        else:
            w_dof = uList[components[2]].dof[rows]
        return numpy.column_stack((u_dof,v_dof,w_dof))

    def writeVectorFunctionXdmf_nodal(self,ar,uList,components,vectorName,spaceSuffix,tCount=0,init=True):
        nDOF_global = uList[components[0]].nDOF_global
        velocity = self._nodalVector(uList,components)
        if ar.global_sync:
            dofMap = uList[components[0]].femSpace.dofMap
            nDOF_owned = (dofMap.dof_offsets_subdomain_owned[ar.rank+1] -
                          dofMap.dof_offsets_subdomain_owned[ar.rank] )
            ar.write_field(self.arGrid, vectorName, velocity, tCount, rank="Vector",
                           dimensions=[dofMap.nDOF_all_processes,3],
                           sync_offsets=dofMap.dof_offsets_subdomain_owned,
                           sync_data=velocity[:nDOF_owned])
        else:
            ar.write_field(self.arGrid, vectorName, velocity, tCount, rank="Vector",
                           dimensions=[nDOF_global,3])

    def writeVectorFunctionXdmf_CrouzeixRaviartP1(self,ar,uList,components,spaceSuffix,tCount=0,init=True):
        return self.writeVectorFunctionXdmf_nodal(ar,uList,components,"_ncp1_CrouzeixRaviart",
                                                  tCount=tCount,init=init)

    def writeMeshXdmf_MonomialDGPK(self,ar,mesh,spaceDim,interpolationPoints,t=0.0,
                                   init=False,meshChanged=False,arGrid=None,tCount=0):
        """
        as a first cut, archive DG monomial spaces using same approach as for element quadrature
        arrays using x = interpolation points (which are just Gaussian quadrature points) as values
        """

        #write out basic geometry if not already done?
        mesh.writeMeshXdmf(ar,"Spatial_Domain",t,init,meshChanged,tCount=tCount)
        #now try to write out a mesh that is a collection of points per element
        spaceSuffix = "_dgpk_Monomial"

        gridName = self.setGridCollectionAndGridElements(init,ar,arGrid,t,spaceSuffix)

        assert len(interpolationPoints.shape) == 3 #make sure have right type of dictionary
        self.mesh = mesh
        if self._needsGrid(t):
            #the space's mesh arrays: written when the mesh changed, else the step they were written at
            meshStep, writeMesh = ar.mesh_step('mesh'+spaceSuffix, tCount, mesh, init or meshChanged)
            Xdmf_NodesPerElement = interpolationPoints.shape[1]
            if ar.global_sync:
                assert ar.writesDatasets, "global_sync not implementedf or text heavy data"
                Xdmf_NumberOfElements= mesh.globalMesh.nElements_global
                elements_dataset = 'elements'+spaceSuffix+str(meshStep)
                nodes_dataset    = 'nodes'+spaceSuffix+str(meshStep)
            else:
                Xdmf_NumberOfElements= interpolationPoints.shape[0]
                elements_dataset = 'elements'+str(ar.rank)+spaceSuffix+str(meshStep)
                nodes_dataset    = 'nodes'+str(ar.rank)+spaceSuffix+str(meshStep)
            Xdmf_NodesGlobal     = Xdmf_NumberOfElements*Xdmf_NodesPerElement
            elements_stem = 'elements'+spaceSuffix+str(meshStep)
            nodes_stem    = 'nodes'+spaceSuffix+str(meshStep)

            self.arGrid = ar.write_grid(self.arGridCollection, gridName, t, tCount)
            ar.write_topology(self.arGrid, "Polyvertex", Xdmf_NumberOfElements,
                              [Xdmf_NumberOfElements, Xdmf_NodesPerElement],
                              elements_dataset, elements_stem,
                              nodes_per_element=Xdmf_NodesPerElement,
                              dtype=GENERATED_INDEX_DTYPE)
            ar.write_geometry(self.arGrid, [Xdmf_NodesGlobal, 3],
                              nodes_dataset, nodes_stem, dtype=interpolationPoints)
            if writeMesh:
                if ar.global_sync:
                    q_l2g = numpy.arange(mesh.nElements_owned*Xdmf_NodesPerElement,dtype=GENERATED_INDEX_DTYPE).reshape((mesh.nElements_owned,Xdmf_NodesPerElement))
                    ar.create_dataset_sync(elements_dataset,
                                           offsets = mesh.globalMesh.elementOffsets_subdomain_owned,
                                           data = q_l2g)
                    ar.create_dataset_sync(nodes_dataset,
                                           offsets = mesh.globalMesh.elementOffsets_subdomain_owned,
                                           data = interpolationPoints[:mesh.nElements_owned])
                else:
                    q_l2g = numpy.arange(Xdmf_NumberOfElements*Xdmf_NodesPerElement,dtype=GENERATED_INDEX_DTYPE).reshape((Xdmf_NumberOfElements,Xdmf_NodesPerElement))
                    if ar.writesDatasets:
                        ar.create_dataset_async(elements_dataset, data = q_l2g)
                        ar.create_dataset_async(nodes_dataset, data = interpolationPoints.flat[:])
                    else:
                        numpy.savetxt(ar.textDataDir+"/"+elements_stem+".txt",q_l2g,fmt='%d')
                        numpy.savetxt(ar.textDataDir+"/"+nodes_stem+".txt",interpolationPoints.flat[:])
        return self.arGrid
    #def
    def writeFunctionXdmf_MonomialDGPK(self,ar,interpolationValues,name,tCount=0,init=True, mesh=None):
        """
        Different than usual FemFunction Write routines since saves values at interpolation points
        need to check on way to save dofs as well
        """
        assert len(interpolationValues.shape) == 2
        if ar.global_sync:
            ar.write_field(self.arGrid, name, interpolationValues, tCount,
                           dimensions=[mesh.globalMesh.nElements_global
                                       *interpolationValues.shape[1]],
                           sync_offsets=mesh.globalMesh.elementOffsets_subdomain_owned,
                           sync_data=interpolationValues[:mesh.nElements_owned])
        else:
            ar.write_field(self.arGrid, name, interpolationValues.flat[:], tCount,
                           dimensions=[interpolationValues.shape[0]
                                       *interpolationValues.shape[1]])

    def writeVectorFunctionXdmf_MonomialDGPK(self,ar,interpolationValues,name,tCount=0,init=True):
        """
        Different than usual FemFunction Write routines since saves values at interpolation points
        need to check on way to save dofs as well
        """
        assert len(interpolationValues.shape) == 3
        Xdmf_NumberOfComponents = interpolationValues.shape[2]
        n_points = interpolationValues.shape[1]
        if ar.global_sync:
            #this rank contributes the elements it owns; the DataItem covers
            #every element's points globally (the previous version sized the
            #temporary by the global count and filled it from the local
            #array, which only agrees on one rank)
            n_owned = self.mesh.nElements_owned
            tmp = numpy.zeros((n_owned*n_points,3),interpolationValues.dtype)
            tmp[:,:Xdmf_NumberOfComponents]=numpy.reshape(interpolationValues[:n_owned].flat,
                                                          (n_owned*n_points,Xdmf_NumberOfComponents))
            ar.write_field(self.arGrid, name, tmp, tCount, rank="Vector",
                           dimensions=[self.mesh.globalMesh.nElements_global*n_points,3],
                           sync_offsets=self.mesh.globalMesh.elementOffsets_subdomain_owned*n_points,
                           sync_data=tmp)
        else:
            Xdmf_NodesGlobal = interpolationValues.shape[0]*n_points
            tmp = numpy.zeros((Xdmf_NodesGlobal,3),interpolationValues.dtype)
            tmp[:,:Xdmf_NumberOfComponents]=numpy.reshape(interpolationValues.flat,(Xdmf_NodesGlobal,Xdmf_NumberOfComponents))
            ar.write_field(self.arGrid, name, tmp, tCount, rank="Vector",
                           dimensions=[Xdmf_NodesGlobal,3])


    def writeMeshXdmf_DGP0(self,ar,mesh,spaceDim,
                           t=0.0,init=False,meshChanged=False,arGrid=None,tCount=0):
        """
        as a first cut, archive piecewise constant space
        """

        #write out basic geometry if not already done?
        meshSpaceSuffix = "Spatial_Domain"
        mesh.writeMeshXdmf(ar,meshSpaceSuffix,t,init,meshChanged,tCount=tCount)
        #now try to write out a mesh that a constant per element
        spaceSuffix = "_dgp0"
        gridName = self.setGridCollectionAndGridElements(init,ar,arGrid,t,spaceSuffix)

        if self._needsGrid(t):
            #mwf hack
            #allow for other types of topologies if the mesh has specified one
            if 'elementTopologyName' in dir(mesh):
                Xdmf_ElementTopology = mesh.elementTopologyName
            else:
                if spaceDim == 1:
                    Xdmf_ElementTopology = "Polyline"
                elif spaceDim == 2:
                    Xdmf_ElementTopology = "Triangle"
                elif spaceDim == 3:
                    Xdmf_ElementTopology = "Tetrahedron"
            #the spatial mesh's own datasets are reused, at the steps writeMeshXdmf wrote them; nothing is
            #written here
            onRank = '' if ar.global_sync else str(ar.rank)
            elementsStep = ar.mesh_step_of('elements'+onRank+meshSpaceSuffix, tCount)
            nodesStep = ar.mesh_step_of('nodes'+onRank+meshSpaceSuffix, tCount)
            if ar.global_sync:
                assert ar.writesDatasets, "global_sync not implemented  for text heavy data"
                elements_dataset = 'elements'+meshSpaceSuffix+str(elementsStep)
                nodes_dataset    = 'nodes'+meshSpaceSuffix+str(nodesStep)
                elements_dtype   = mesh.globalMesh.nodeNumbering_subdomain2global
            else:
                elements_dataset = 'elements'+str(ar.rank)+meshSpaceSuffix+str(elementsStep)
                nodes_dataset    = 'nodes'+str(ar.rank)+meshSpaceSuffix+str(nodesStep)
                elements_dtype   = mesh.elementNodesArray
            #mwf hack, allow for a mixed element mesh
            if mesh.nNodes_element is None:
                assert 'xdmf_topology' in dir(mesh)
                elements_dims = [len(mesh.xdmf_topology)]
            else:
                elements_dims = [mesh.nElements_global, mesh.nNodes_element]
            self.arGrid = ar.write_grid(self.arGridCollection, gridName, t, tCount)
            ar.write_topology(self.arGrid, Xdmf_ElementTopology, mesh.nElements_global,
                              elements_dims, elements_dataset,
                              'elements'+meshSpaceSuffix, dtype=elements_dtype)
            ar.write_geometry(self.arGrid, [mesh.nNodes_global, 3],
                              nodes_dataset, 'nodes'+meshSpaceSuffix,
                              dtype=mesh.nodeArray)
        return self.arGrid
    #def
    def writeFunctionXdmf_DGP0(self,ar,u,tCount=0,init=True):
        name = u.name.replace(' ','_')
        mesh = u.femSpace.elementMaps.mesh
        if ar.global_sync:
            ar.write_field(self.arGrid, name, u.dof, tCount, center="Cell",
                           dimensions=[mesh.globalMesh.nElements_global],
                           sync_offsets=mesh.globalMesh.elementOffsets_subdomain_owned,
                           sync_data=u.dof[:mesh.nElements_owned])
        else:
            ar.write_field(self.arGrid, name, u.dof, tCount, center="Cell",
                           dimensions=[mesh.nElements_global])

    def writeVectorFunctionXdmf_DGP0(self,ar,uList,components,vectorName,tCount=0,init=True):
        #this referred to a bare `u` that is not a parameter of this
        #function, so every call raised NameError -- including in the
        #default global_sync configuration. The mesh comes from the first
        #component, matching u_dof below.
        mesh = uList[components[0]].femSpace.elementMaps.mesh
        velocity = self._nodalVector(uList,components)

        if ar.global_sync:
            ar.write_field(self.arGrid, vectorName, velocity, tCount,
                           center="Cell", rank="Vector",
                           dimensions=[mesh.globalMesh.nElements_global,3],
                           sync_offsets=mesh.globalMesh.elementOffsets_subdomain_owned,
                           sync_data=velocity[:mesh.nElements_owned])
        else:
            #the non-HDF path had no else branch at all, so with
            #--useTextArchive this Attribute got a DataItem containing no
            #data reference. write_field writes a sidecar instead.
            ar.write_field(self.arGrid, vectorName, velocity, tCount,
                           center="Cell", rank="Vector",
                           dimensions=[mesh.nElements_global,3])

    def writeMeshXdmf_P1Bubble(self,ar,mesh,spaceDim,dofMap,t=0.0,
                               init=False,meshChanged=False,arGrid=None,tCount=0):
        """
        represent P1 bubble space using just vertices for now
        """
        mesh.writeMeshXdmf(ar,"Spatial_Domain",t,init,meshChanged,tCount=tCount)
        spaceSuffix = "_c0p1_Bubble%s" % tCount
        gridName = self.setGridCollectionAndGridElements(init,ar,arGrid,t,spaceSuffix)

        if self._needsGrid(t):
            #the space's mesh arrays: written when the mesh changed, else the step they were written at
            meshStep, writeMesh = ar.mesh_step('mesh'+spaceSuffix, tCount, mesh, init or meshChanged)
            if spaceDim == 1:
                Xdmf_ElementTopology = "Polyline"
            elif spaceDim == 2:
                Xdmf_ElementTopology = "Triangle"
            elif spaceDim == 3:
                Xdmf_ElementTopology = "Tetrahedron"
            Xdmf_NodesPerElement = spaceDim+1 #just handle vertices for now
            Xdmf_NumberOfNodes   = mesh.nNodes_global
            if  ar.global_sync:
                assert ar.writesDatasets, "global_sync not implemented for text heavy data"
                Xdmf_NumberOfElements= mesh.globalMesh.nElements_global
                elements_dataset = 'elements'+spaceSuffix+str(meshStep)
                nodes_dataset    = 'nodes'+spaceSuffix+str(meshStep)
            else:
                Xdmf_NumberOfElements= mesh.nElements_global
                elements_dataset = 'elements'+str(ar.rank)+spaceSuffix+str(meshStep)
                nodes_dataset    = 'nodes'+str(ar.rank)+spaceSuffix+str(meshStep)
            elements_stem = 'elements'+spaceSuffix+str(meshStep)
            nodes_stem    = 'nodes'+spaceSuffix+str(meshStep)

            self.arGrid = ar.write_grid(self.arGridCollection, gridName, t, tCount)
            ar.write_topology(self.arGrid, Xdmf_ElementTopology, Xdmf_NumberOfElements,
                              [Xdmf_NumberOfElements, Xdmf_NodesPerElement],
                              elements_dataset, elements_stem,
                              dtype=mesh.elementNodesArray)
            ar.write_geometry(self.arGrid, [Xdmf_NumberOfNodes, 3],
                              nodes_dataset, nodes_stem, dtype=mesh.nodeArray)
            if writeMesh:
                if ar.global_sync:
                    #c0p1 mapping for now
                    ar.create_dataset_sync(elements_dataset,
                                           offsets = mesh.globalMesh.elementOffsets_subdomain_owned,
                                           data = mesh.elementNodesArray)
                    ar.create_dataset_sync(nodes_dataset,
                                           offsets = mesh.globalMesh.nodeOffsets_subdomain_owned,
                                           data = mesh.nodeArray)
                elif ar.writesDatasets:
                    ar.create_dataset_async(elements_dataset, data = mesh.elementNodesArray)
                    ar.create_dataset_async(nodes_dataset, data = mesh.nodeArray)
                else:
                    numpy.savetxt(ar.textDataDir+"/"+elements_stem+".txt",mesh.elementNodesArray,fmt='%d')
                    numpy.savetxt(ar.textDataDir+"/"+nodes_stem+".txt",mesh.nodeArray)
        return self.arGrid
    #def
    def writeFunctionXdmf_P1Bubble(self,ar,u,tCount=0,init=True):
        #this read ar.sync_global, which does not exist -- the attribute
        #is global_sync -- so every call raised AttributeError
        name = u.name.replace(' ','_')
        mesh = u.femSpace.mesh
        #just write out nodal part right now
        if ar.global_sync:
            ar.write_field(self.arGrid, name, u.dof, tCount,
                           dimensions=[mesh.globalMesh.nNodes_global],
                           sync_offsets=mesh.globalMesh.nodeOffsets_subdomain_owned,
                           sync_data=u.dof[0:mesh.nNodes_owned])
        else:
            ar.write_field(self.arGrid, name, u.dof[0:mesh.nNodes_global], tCount,
                           dimensions=[mesh.nNodes_global])

    def writeFunctionXdmf_C0P2Lagrange(self,ar,u,tCount=0,init=True):
        #the text branch here read `assert Fasle` -- a typo for False, so it
        #raised NameError rather than the intended AssertionError.
        #write_field raises the assertion itself.
        if ar.global_sync:
            owned = u.femSpace.dofMap.dof_offsets_subdomain_owned
            ar.write_field(self.arGrid, u.name, u.dof, tCount,
                           dimensions=[u.femSpace.dofMap.nDOF_all_processes],
                           sync_offsets=owned,
                           sync_data=u.dof[:(owned[ar.rank+1] - owned[ar.rank])])
        else:
            #Dimensions comes from the array rather than u.nDOF_global: the
            #DataItem describes exactly what is written, and the two differ
            #when the caller passed a foreign array through the residual
            #adapter (phi_s is a vertex field, not a DOF vector of this space)
            ar.write_field(self.arGrid, u.name, u.dof, tCount)

    def writeMeshXdmf_C0PkSubcells(self,ar,mesh,dofMap,archiveName,subcells,topology,
                                   t=0.0,init=False,meshChanged=False,arGrid=None,tCount=0):
        """
        Write the grid the fields of an any-order C0 space (``FemTools.C0_AffinePolynomialOnSimplex`` / ``OnCube``)
        are attached to: every element split into order**nd linear (multilinear on cubes) sub-cells whose
        vertices are the dof points (``dofMap.lagrangeNodesArray``), so a field is stored as its complete dof
        vector (hot start reads it back exactly) and viewed as the piecewise-linear interpolant of the dof
        values. For Lagrange spaces those are the nodal values; for Bernstein spaces the picture is the control
        net (within O(h^2) of the function, inside its bounds).

        ``archiveName`` is the space's name in the grid and dataset names (``c0p<p>_<family>_<nodes>``,
        ``c0q<p>_<nodes>``), ``subcells`` the sub-cells as local dof indices (n, vertices per cell) and
        ``topology`` their Xdmf type. The arrays are written when the mesh changed (``mesh_step``).
        """
        mesh.writeMeshXdmf(ar,"Spatial_Domain",t,init,meshChanged,tCount=tCount)
        spaceSuffix = "_"+archiveName
        gridName = self.setGridCollectionAndGridElements(init,ar,arGrid,t,spaceSuffix)
        if self._needsGrid(t):
            #the space's mesh arrays: written when the mesh changed, else the step they were written at
            meshStep, writeMesh = ar.mesh_step('mesh'+spaceSuffix, tCount, mesh, init or meshChanged)
            nSub = subcells.shape[0]
            if ar.global_sync:
                n_elements       = mesh.globalMesh.nElements_global*nSub
                nodes_dims       = [dofMap.nDOF_all_processes,3]
                elements_dataset = 'elements'+spaceSuffix+str(meshStep)
                nodes_dataset    = 'nodes'+spaceSuffix+str(meshStep)
            else:
                n_elements       = mesh.nElements_global*nSub
                nodes_dims       = [dofMap.nDOF,3]
                elements_dataset = 'elements'+str(ar.rank)+spaceSuffix+str(meshStep)
                nodes_dataset    = 'nodes'+str(ar.rank)+spaceSuffix+str(meshStep)
            elements_dims = [n_elements,subcells.shape[1]]
            elements_stem = 'elements'+spaceSuffix+str(meshStep)
            nodes_stem    = 'nodes'+spaceSuffix+str(meshStep)
            self.arGrid = ar.write_grid(self.arGridCollection,gridName,t,tCount)
            ar.write_topology(self.arGrid,topology,n_elements,
                              elements_dims,elements_dataset,elements_stem,
                              dtype=(dofMap.subdomain2global if ar.global_sync else dofMap.l2g))
            ar.write_geometry(self.arGrid,nodes_dims,nodes_dataset,nodes_stem,
                              dtype=dofMap.lagrangeNodesArray)
            def subElements(nElements):
                return dofMap.l2g[:nElements][:,subcells].reshape(-1,subcells.shape[1])
            if not ar.writesDatasets:
                assert not ar.global_sync, "global_sync is not implemented for text heavy data"
                if writeMesh:
                    numpy.savetxt(ar.textDataDir+"/"+elements_stem+".txt",subElements(mesh.nElements_global),fmt='%d')
                    numpy.savetxt(ar.textDataDir+"/"+nodes_stem+".txt",dofMap.lagrangeNodesArray)
                return self.arGrid
            if writeMesh:
                if ar.global_sync:
                    owned = dofMap.dof_offsets_subdomain_owned
                    ar.create_dataset_sync(elements_dataset,
                                           offsets = nSub*numpy.asarray(mesh.globalMesh.elementOffsets_subdomain_owned),
                                           data = dofMap.subdomain2global[subElements(mesh.nElements_owned)])
                    ar.create_dataset_sync(nodes_dataset,
                                           offsets = owned,
                                           data = dofMap.lagrangeNodesArray[:owned[ar.rank+1]-owned[ar.rank]])
                else:
                    ar.create_dataset_async(elements_dataset,data = subElements(mesh.nElements_global))
                    ar.create_dataset_async(nodes_dataset,data = dofMap.lagrangeNodesArray)
        return self.arGrid

    def writeVectorFunctionXdmf_P1Bubble(self,ar,uList,components,vectorName,spaceSuffix,tCount=0,init=True):
        mesh = uList[components[0]].femSpace.mesh
        if ar.global_sync:
            nDOF_global = mesh.globalMesh.nNodes_global
            nDOF_local = (mesh.globalMesh.nodeOffsets_subdomain_owned[ar.rank+1] -
                          mesh.globalMesh.nodeOffsets_subdomain_owned[ar.rank])
            velocity = self._nodalVector(uList,components,n_rows=nDOF_local)
            ar.write_field(self.arGrid, vectorName, velocity, tCount, rank="Vector",
                           dimensions=[nDOF_global,3],
                           sync_offsets=mesh.globalMesh.nodeOffsets_subdomain_owned,
                           sync_data=velocity)
        else:
            nDOF_global = mesh.nNodes_global
            velocity = self._nodalVector(uList,components,n_rows=nDOF_global)
            ar.write_field(self.arGrid, vectorName, velocity, tCount, rank="Vector",
                           dimensions=[nDOF_global,3])

    def writeMeshXdmf_particles(self,ar,mesh,spaceDim,x,t=0.0,
                                init=False,meshChanged=False,arGrid=None,tCount=0,
                                spaceSuffix = "_particles"):
        """
        write out arbitrary set of points on a mesh
        """
        #write out basic geometry if not already done?
        mesh.writeMeshXdmf(ar,"Spatial_Domain",t,init,meshChanged,tCount=tCount)
        #now try to write out a mesh that is a collection of points per element

        gridName = self.setGridCollectionAndGridElements(init,ar,arGrid,t,spaceSuffix)
        nPoints = numpy.cumprod(x.shape)[-2]
        if self._needsGrid(t):
            Xdmf_NodesPerElement = 1
            #the dataset names carry the rank before the space suffix while the
            #sidecar names omit it; both predate write_field's convention
            elements_dataset = 'elements'+str(ar.rank)+spaceSuffix+str(tCount)
            nodes_dataset    = 'nodes'+str(ar.rank)+spaceSuffix+str(tCount)
            elements_stem    = 'elements'+spaceSuffix+str(tCount)
            nodes_stem       = 'nodes'+spaceSuffix+str(tCount)

            self.arGrid = ar.write_grid(self.arGridCollection, gridName, t, tCount)
            ar.write_topology(self.arGrid, "Polyvertex", nPoints,
                              [nPoints, Xdmf_NodesPerElement],
                              elements_dataset, elements_stem,
                              nodes_per_element=Xdmf_NodesPerElement,
                              dtype=GENERATED_INDEX_DTYPE)
            ar.write_geometry(self.arGrid, [nPoints, 3],
                              nodes_dataset, nodes_stem, dtype=x)

            #the references above are written every pass; the arrays only when
            #the mesh actually changed
            if init or meshChanged:
                q_l2g = numpy.arange(nPoints*Xdmf_NodesPerElement,
                                     dtype=GENERATED_INDEX_DTYPE).reshape((nPoints,Xdmf_NodesPerElement))
                if ar.writesDatasets:
                    ar.create_dataset_async(elements_dataset, data = q_l2g)
                    ar.create_dataset_async(nodes_dataset, data = x.flat[:])
                else:
                    numpy.savetxt(ar.textDataDir+"/"+elements_stem+".txt",q_l2g,fmt='%d')
                    numpy.savetxt(ar.textDataDir+"/"+nodes_stem+".txt",x.flat[:])
        return self.arGrid
    #def
    def writeScalarXdmf_particles(self,ar,u,name,tCount=0,init=True):
        nPoints = numpy.cumprod(u.shape)[-1]
        ar.write_field(self.arGrid, name, u.flat[:], tCount,
                       dimensions=[nPoints])

    def writeVectorXdmf_particles(self,ar,u,name,tCount=0,init=True):
        nPoints = numpy.cumprod(u.shape)[-2]
        Xdmf_NumberOfComponents = u.shape[-1]
        #force a 3-component vector since the points are 3D
        tmp = numpy.zeros((nPoints,3),'d')
        tmp[:,:Xdmf_NumberOfComponents] = numpy.reshape(
            u.flat,(nPoints,Xdmf_NumberOfComponents))
        ar.write_field(self.arGrid, name, tmp, tCount, rank="Vector",
                       dimensions=[nPoints,3])

    def writeMeshXdmf_LowestOrderMixed(self,ar,mesh,spaceDim,t=0.0,init=False,meshChanged=False,arGrid=None,tCount=0,
                                       spaceSuffix = "_RT0"):
        #write out basic geometry if not already done?
        mesh.writeMeshXdmf(ar,"Spatial_Domain",t,init,meshChanged,tCount=tCount)
        #now try to write out a mesh that matches RT0 velocity as dgp1 lagrange
        gridName = self.setGridCollectionAndGridElements(init,ar,arGrid,t,spaceSuffix)
        self.mesh = mesh
        if self._needsGrid(t):
            self._writeDiscontinuousVertexMesh(ar,gridName,mesh,spaceDim,t,tCount,
                                               spaceSuffix,init,meshChanged)
        return self.arGrid
    #def
    def writeVectorFunctionXdmf_LowestOrderMixed(self,ar,u,tCount=0,init=True,spaceSuffix="_RT0",name="velocity"):
        Xdmf_NumberOfComponents = u.shape[2]
        Xdmf_StorageDim = 3
        n_points = u.shape[1]
        if ar.global_sync:
            #this rank contributes the elements it owns; the previous version
            #wrote the whole local array under the global name, which only
            #agrees on one rank
            n_owned = self.mesh.nElements_owned
            tmp = numpy.zeros((n_owned*n_points,Xdmf_StorageDim),u.dtype)
            tmp[:,:Xdmf_NumberOfComponents]=numpy.reshape(u[:n_owned].flat,(n_owned*n_points,Xdmf_NumberOfComponents))
            ar.write_field(self.arGrid, name, tmp, tCount, rank="Vector",
                           dimensions=[self.mesh.globalMesh.nElements_global*n_points,Xdmf_StorageDim],
                           sync_offsets=self.mesh.globalMesh.elementOffsets_subdomain_owned*n_points,
                           sync_data=tmp)
        else:
            Xdmf_NodesGlobal = u.shape[0]*n_points
            tmp = numpy.zeros((Xdmf_NodesGlobal,Xdmf_StorageDim),u.dtype)
            tmp[:,:Xdmf_NumberOfComponents]=numpy.reshape(u.flat,(Xdmf_NodesGlobal,Xdmf_NumberOfComponents))
            ar.write_field(self.arGrid, name, tmp, tCount, rank="Vector",
                           dimensions=[Xdmf_NodesGlobal,Xdmf_StorageDim])

    #: what a reader needs to rebuild an H(div) field from the archive (writeFunctionXdmf_Hdiv, readHdivField)
    def writeFunctionXdmf_Hdiv(self,ar,f,tCount=0,init=False,meshChanged=False,name=None):
        """
        Write the dofs of a field of an H(div) space (``FemTools.Hdiv_AffineOnSimplex``: RT0, BDM1, RT1, BDM2, the
        moment-dof ``rt1m``; ``Hdiv_AffineOnCube`` / ``Hdiv_MultilinearOnCube``: RT0 on quadrilaterals and
        hexahedra), in a form :func:`readHdivField` rebuilds it from, as datasets (the dof vector of an H(div)
        space belongs to no node or cell, so no grid carries it):

        * ``<name>_t<step>`` (global_sync; ``<name>_p<rank>_t<step>`` per rank): the dof vector. Global: the
          dofs of every rank's faces (and, for the spaces that have them, elements: the interior dofs of RT1,
          BDM2, ``rt1m``), in the global numbering of ``FaceDOFMap`` (the owned dofs of rank 0, then of rank 1,
          ...). Per rank: this rank's dofs, local numbering, ghosts last. A face dof is the flux density of the
          field along the *global normal* of its face (the one fixed by the face's vertices sorted by global
          vertex number: ``FaceDOFMap``); an interior dof is a moment against the reference test field.
        * ``hdivl2g_<family>_s<step>``: ``(elements, dim)`` the dof of each local basis function of each element
          (face-major, the vertices of a BDM1 face in increasing order, interior dofs last), in the numbering of
          the dof vector, one row per element in the order of the mesh's ``elements`` dataset (global: the global
          element order).
        * ``hdivsign_<family>_s<step>``: ``(elements, dim)`` int8, +1 where the global normal of the face is the
          element's outward normal, -1 where it is the inward one: the local basis function (outward flux
          density, contravariant Piola image of the reference one) is multiplied by it.

        ``<family>`` is the family of the space (``rt0``, ``bdm1``, ``rt1m``, ...) and ``_cube`` after it for the
        spaces on quadrilaterals and hexahedra (:func:`hdivArchiveFamily`): the name says which Piola map the
        reader applies (the Jacobian of the element at the point, ``Hdiv_MultilinearOnCube``, which on a
        parallelogram or parallelepiped is the constant one of ``Hdiv_AffineOnCube``; the Jacobian of the
        vertex simplex for the simplices). The space is also named by the length of a row (``dim``).

        ``l2g`` and ``sign`` are one group (``AR_base.array_step``): written when either differs from what this
        archive wrote for the space before (another element-to-dof map after an adapted or redistributed mesh;
        other signs after a mesh whose face orientations flipped), else the earlier step's are named by a soft link
        of the per-step name. A mesh that only moves leaves them alone and the dof vector and the mesh's nodes
        (``AR_base.mesh_step``) are written every step. The element vertices and nodes are those of the mesh
        dataset ``Spatial_Domain`` (``elementsSpatial_Domain<step>``, ``nodesSpatial_Domain<step>``).
        """
        if not ar.writesDatasets:
            #a text archive has no datasets to name: the vertex values of the velocity are what it holds
            return
        space = f.femSpace
        dm = space.dofMap
        mesh = space.mesh
        family = hdivArchiveFamily(space)
        name = name or f.name
        nOwned = mesh.nElements_owned
        #sign is +-1: int8
        sign = numpy.asarray(dm.sign[:nOwned]).astype('int8')
        if ar.global_sync:
            l2g = numpy.asarray(dm.subdomain2global)[dm.l2g[:nOwned]]
        else:
            l2g = numpy.asarray(dm.l2g[:nOwned])
        step, writeArrays = ar.array_step('hdiv_'+family, tCount, (l2g,sign), init or meshChanged)
        onRank = '' if ar.global_sync else str(ar.rank)
        l2gDataset = 'hdivl2g'+onRank+'_'+family+'_s'+str(step)
        signDataset = 'hdivsign'+onRank+'_'+family+'_s'+str(step)
        if step < tCount:
            for dataset in (l2gDataset,signDataset):
                ar._aliasEarlierStep(dataset,tCount)
        elif writeArrays:
            if ar.global_sync:
                ar.create_dataset_sync(l2gDataset,mesh.globalMesh.elementOffsets_subdomain_owned,l2g)
                ar.create_dataset_sync(signDataset,mesh.globalMesh.elementOffsets_subdomain_owned,sign)
            else:
                ar.create_dataset_async(l2gDataset,l2g)
                ar.create_dataset_async(signDataset,sign)
        if ar.global_sync:
            owned = dm.dof_offsets_subdomain_owned
            ar.create_dataset_sync("{0:s}_t{1:d}".format(name,tCount),owned,
                                   numpy.asarray(f.dof[:owned[ar.rank+1]-owned[ar.rank]]))
        else:
            ar.create_dataset_async("{0:s}_p{1:d}_t{2:d}".format(name,ar.rank,tCount),numpy.asarray(f.dof))


def hdivArchiveFamily(space):
    """The family name the H(div) archive uses for ``space`` (a ``FemTools.Hdiv_*`` instance): its family
    (``rt0``, ``bdm1``, ``rt1m``, ...), and ``_cube`` after it on quadrilaterals and hexahedra."""
    return space.family + ("_cube" if getattr(space,"cell","simplex") == "cube" else "")


class ArchivedHdivField(object):
    """
    An H(div) field read from the archive (:func:`readHdivField`), without a mesh or a space object: the
    dof vector, the element-to-dof maps and signs, and the element vertices and node coordinates of the
    archived mesh. ``evaluate(xi)`` is ``Hdiv_AffineOnSimplex.evaluate`` (``family`` of a simplex mesh) or
    ``Hdiv_AffineOnCube.evaluate`` (``..._cube``: reference points in [-1,1]^nd, the Jacobian taken at the point)
    on those arrays: the same operations, so the same values to the last bit as the field that was written, element
    by element.
    """
    def __init__(self,family,nd,dof,l2g,sign,elementNodes,nodes):
        self.cube = family.endswith("_cube")
        self.family, self.nd = (family[:-len("_cube")] if self.cube else family), nd
        self.dof, self.l2g, self.sign = dof, l2g, sign
        self.elementNodes, self.nodes = elementNodes, nodes
    def _space(self):
        from . import HdivSpaces
        return (HdivSpaces.HdivCubeSpace if self.cube else HdivSpaces.HdivSpace)(self.nd,self.family)
    def _points(self,xiArray):
        return numpy.asarray(xiArray,dtype='d').reshape(len(xiArray),-1)[:,:self.nd]
    def elementJacobians(self):
        """J (nE,nd,nd), J[eN,I,i] = d x_I / d xi_i, from the element vertices (simplex meshes). The Jacobian of a
        quadrilateral or hexahedron varies over the element: use :meth:`mapAt`."""
        if self.cube:
            raise ValueError("the Jacobian of a quadrilateral / hexahedron varies over the element: use mapAt(xi)")
        nd = self.nd
        X = numpy.asarray(self.nodes)
        en = numpy.asarray(self.elementNodes)
        return (X[en[:,1:]] - X[en[:,:1]])[:,:,:nd].transpose(0,2,1)
    def mapAt(self,xiArray):
        """x (nE,nQ,3) and J (nE,nQ,nd,nd) of the element maps of a quadrilateral / hexahedral mesh at the
        reference points xiArray (nQ,>=nd) of [-1,1]^nd (``Hdiv_AffineOnCube.mapAt``)."""
        from . import HdivSpaces
        return HdivSpaces.cube_map(numpy.asarray(self.nodes)[numpy.asarray(self.elementNodes)],self._points(xiArray))
    def basisValues(self,xiArray):
        """Physical basis values (nE,nQ,dim,nd) at the reference points xiArray (nQ,>=nd) of every element, with the
        sign of the faces applied (``getVectorBasisValues`` of the space)."""
        space = self._space()
        xi = self._points(xiArray)
        if self.cube:
            _,J = self.mapAt(xi)
            det = numpy.abs(numpy.linalg.det(J))
            values = numpy.einsum('eqIi,qni->eqnI',J,space.tabulate(xi).values)/det[:,:,None,None]
        else:
            values = space.piola(self.elementJacobians(),space.tabulate(xi).values)
        return values*self.sign[:,None,:,None]
    def evaluate(self,xiArray):
        """The vector field (nE,nQ,nd) at reference points xiArray (nQ,>=nd) of every element."""
        return numpy.einsum('eqid,ei->eqd',self.basisValues(xiArray),numpy.asarray(self.dof)[self.l2g])
    def divergence(self,xiArray=None):
        """The divergence of the field: (nE,) when it is constant on every element (RT0, BDM1 on simplices; none on a
        quadrilateral / hexahedron, which may be a general one), else (nE,nQ) at reference points xiArray (nQ,>=nd)
        (RT1, ``rt1m``, BDM2, the cube spaces)."""
        space = self._space()
        coef = numpy.asarray(self.dof)[self.l2g]
        if xiArray is None:
            if self.cube or not space.constant_divergence:
                raise ValueError("the divergence of %s%s is not constant on an element: pass reference points"
                                 % (self.family," on quadrilaterals / hexahedra" if self.cube else ""))
            detJ = numpy.abs(numpy.linalg.det(self.elementJacobians()))
            return numpy.einsum('ei,ei->e',self.sign*space.divergence[None,:]/detJ[:,None],coef)
        xi = self._points(xiArray)
        if self.cube:
            det = numpy.abs(numpy.linalg.det(self.mapAt(xi)[1]))
        else:
            det = numpy.abs(numpy.linalg.det(self.elementJacobians()))[:,None]
        div = self.sign[:,None,:]*space.tabulate(xi).grads[None,:,:]/det[:,:,None]
        return numpy.einsum('eqi,ei->eq',div,coef)


def readHdivField(hdfFile,name,tCount,family,rank=None,meshName="Spatial_Domain",space=None):
    """
    Rebuild an H(div) field from the datasets of :meth:`XdmfWriter.writeFunctionXdmf_Hdiv`.

    ``hdfFile`` is an open ``h5py.File`` (or an archive); ``family`` is the one the writer named the arrays with
    (:func:`hdivArchiveFamily`: ``rt0``, ``bdm1``, ``rt1m`` on simplices, ``rt0_cube`` on quadrilaterals and
    hexahedra); ``rank`` None reads a global archive (any task count wrote it: one set of global arrays), a number reads
    that rank's datasets of a per-rank archive. Returns an :class:`ArchivedHdivField`.

    With ``space`` (a ``FemTools.Hdiv_*`` space of this run's mesh) the result is instead a
    :class:`FemTools.FiniteElementFunction` on it, with the archived dofs: the hot start of an H(div) field. The
    archive is read through the space's own dof map and nothing is recomputed, so the dofs are the written ones bit
    for bit: a global archive holds each dof once, as its owner computed it, and every rank gets the owner's value
    of the dofs it only holds as a ghost (what the writer wrote; the rank's own copy of such a dof differed from it
    by round-off); a per-rank archive gives the rank's whole vector back. The archived element-to-dof map and signs
    of this rank's owned elements must be the space's (the run that wrote them had this mesh, this partition and these
    face orientations): otherwise a ``ValueError`` names it, and a hot start on another partition has to go through
    the solution (the velocity is recomputed from it).
    """
    hdfFile = getattr(hdfFile,"hdfFile",hdfFile)
    if space is not None:
        return _hdivFunctionOnSpace(hdfFile,name,tCount,family,rank,space)
    onRank = '' if rank is None else str(rank)
    dof = hdfFile[("{0:s}_t{1:d}".format(name,tCount) if rank is None else
                   "{0:s}_p{1:d}_t{2:d}".format(name,rank,tCount))][...]
    l2g = hdfFile['hdivl2g'+onRank+'_'+family+'_s'+str(tCount)][...]
    sign = hdfFile['hdivsign'+onRank+'_'+family+'_s'+str(tCount)][...].astype('d')
    elementNodes = hdfFile['elements'+onRank+meshName+str(tCount)][...]
    nodes = hdfFile['nodes'+onRank+meshName+str(tCount)][...]
    nNodes = elementNodes.shape[1]
    if family.endswith("_cube"):
        nd = {4:2,8:3}[nNodes]
    else:
        nd = nNodes-1
    return ArchivedHdivField(family,nd,dof,l2g,sign,elementNodes,nodes)


def _hdivFunctionOnSpace(hdfFile,name,tCount,family,rank,space):
    """:func:`readHdivField` with a ``space``: the archived dofs as a ``FiniteElementFunction`` on it."""
    from . import FemTools, Comm
    if hdivArchiveFamily(space) != family:
        raise ValueError("the H(div) field %s was archived in the family %s, the space is %s" %
                         (name,family,hdivArchiveFamily(space)))
    dm, mesh = space.dofMap, space.mesh
    nOwned = mesh.nElements_owned
    sign = numpy.asarray(dm.sign[:nOwned]).astype('int8')
    if rank is None:
        globalMesh = getattr(mesh,'globalMesh',None)
        me = Comm.get().rank()
        offsets = (numpy.asarray(globalMesh.elementOffsets_subdomain_owned) if globalMesh is not None
                   else numpy.array([0,mesh.nElements_global]))
        first, last = int(offsets[me]), int(offsets[me+1])
        l2g = numpy.asarray(dm.subdomain2global)[dm.l2g[:nOwned]]
        onRank, dofName = '', "{0:s}_t{1:d}".format(name,tCount)
    else:
        first, last = 0, nOwned
        l2g = numpy.asarray(dm.l2g[:nOwned])
        onRank, dofName = str(rank), "{0:s}_p{1:d}_t{2:d}".format(name,rank,tCount)
    l2gAr = hdfFile['hdivl2g'+onRank+'_'+family+'_s'+str(tCount)][first:last]
    signAr = hdfFile['hdivsign'+onRank+'_'+family+'_s'+str(tCount)][first:last]
    if l2gAr.shape != l2g.shape or not (numpy.array_equal(l2gAr,l2g) and numpy.array_equal(signAr,sign)):
        raise ValueError("the H(div) field %s was written on another mesh, partition or face orientation than this "
                         "rank's (its element-to-dof map or signs of the owned elements differ): its dofs cannot be "
                         "put on this space" % name)
    vector = hdfFile[dofName][...]
    if rank is None:
        if len(vector) != dm.nDOF_all_processes:
            raise ValueError("the H(div) field %s has %d dofs, the space %d" % (name,len(vector),dm.nDOF_all_processes))
        dof = vector[numpy.asarray(dm.subdomain2global)]
    else:
        if len(vector) != dm.nDOF:
            raise ValueError("the H(div) field %s has %d dofs on rank %d, the space %d" % (name,len(vector),rank,dm.nDOF))
        dof = vector.copy()
    f = FemTools.FiniteElementFunction(space,dof=numpy.ascontiguousarray(dof),dim_dof=1,name=name,isVector=False)
    #every dof has a value: the owners' (global archive) or the rank's own (per-rank)
    f.known = numpy.ones(dm.nDOF,dtype=bool)
    f.normalDefect = 0.0
    return f
