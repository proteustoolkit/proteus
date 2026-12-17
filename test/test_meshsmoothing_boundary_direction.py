"""C50 R1: MeshSmoothing.cyFindBoundaryDirectionTriangle takes the sliding direction of a free boundary node from the
edges of the boundary only (an edge of exactly one triangle), not from a diagonal that joins two boundary nodes through
the interior.

On a structured triangular mesh of the unit square every wall is straight, so a Laplace sweep over the boundary nodes
must leave each of them on its wall; the corners are fixed. The measure is the largest distance of a boundary node from
the boundary of the square after the sweep.
"""
import numpy as np
import pytest

from proteus import Comm
Comm.init()
from proteus import MeshTools
from proteus import MeshSmoothing as ms
from proteus import MoveMeshMonitor as mmm


def _mesh(nx, ny):
    mesh = MeshTools.TriangularMesh()
    mesh.generateTriangularMeshFromRectangularGrid(nx, ny, 1., 1.)
    mesh.partitionMesh(nLayersOfOverlap=0, parallelPartitioningType=MeshTools.MeshParallelPartitioningTypes.element)
    return mesh.subdomainMesh


def _off_wall(mesh, nodes):
    x = nodes[:, 0]
    y = nodes[:, 1]
    dist = np.minimum.reduce([np.abs(x), np.abs(1. - x), np.abs(y), np.abs(1. - y)])
    return dist[mesh.nodeMaterialTypes != 0].max()


def _sweep(mesh, nodes):
    corners = mmm.getCornerNodesTriangle(mesh.nodeArray, mesh.nodeStarArray, mesh.nodeStarOffsets,
                                         mesh.nodeMaterialTypes, mesh.nNodes_owned,
                                         elementNodesArray=mesh.elementNodesArray)
    fixed = np.zeros(len(nodes), dtype=np.int32)
    fixed[corners] = 1
    ms.smoothNodesLaplace(nodeArray_=nodes, nodeStarOffsets=mesh.nodeStarOffsets, nodeStarArray=mesh.nodeStarArray,
                          nodeMaterialTypes=mesh.nodeMaterialTypes, nNodes_owned=mesh.nNodes_owned, nd=2,
                          simultaneous=True, smoothBoundaries=True, fixedNodesBoolArray=fixed, alpha=0.,
                          nodeElementOffsets=mesh.nodeElementOffsets, nodeElementsArray=mesh.nodeElementsArray,
                          elementNodesArray=mesh.elementNodesArray)
    return nodes


def _slide_boundary_nodes(mesh):
    """a copy of the nodes with every boundary node moved along its wall (corners untouched)"""
    rng = np.random.default_rng(3)
    nodes = np.array(mesh.nodeArray, dtype=np.float64)
    h = 0.2 / max(np.sqrt(mesh.nNodes_global), 1.)
    for i in np.flatnonzero(mesh.nodeMaterialTypes):
        p = nodes[i]
        if np.isclose(p[0], 0.) or np.isclose(p[0], 1.):
            if 0. < p[1] < 1.:
                nodes[i, 1] += h * rng.uniform(-1, 1)
        elif 0. < p[0] < 1.:
            nodes[i, 0] += h * rng.uniform(-1, 1)
    return nodes


@pytest.mark.parametrize('nx,ny', [(5, 4), (7, 7), (11, 6), (9, 13)])
def test_a_laplace_sweep_leaves_free_boundary_nodes_on_a_straight_wall(nx, ny):
    mesh = _mesh(nx, ny)
    nodes = _slide_boundary_nodes(mesh)
    assert _off_wall(mesh, nodes) < 1e-14
    nodes = _sweep(mesh, nodes)
    assert _off_wall(mesh, nodes) < 1e-12




def test_a_2d_boundary_sweep_without_the_element_tables_is_refused():
    mesh = _mesh(5, 4)
    nodes = np.array(mesh.nodeArray, dtype=np.float64)
    with pytest.raises(ValueError, match="boundary edges"):
        ms.smoothNodesLaplace(nodeArray_=nodes, nodeStarOffsets=mesh.nodeStarOffsets,
                              nodeStarArray=mesh.nodeStarArray, nodeMaterialTypes=mesh.nodeMaterialTypes,
                              nNodes_owned=mesh.nNodes_owned, nd=2, simultaneous=True, smoothBoundaries=True)
