"""`FiredrakeHost`: the `UFLHost` of Firedrake (`zoomy_core.uflsolver`).

Independent of `firedrake_solver.py`: the split solvers of `zoomy_core.uflsolver` run on this
host, the older `FiredrakeHyperbolicSolver` is unchanged.
"""
import firedrake as fd
import ufl
from firedrake.assemble import get_assembler
from mpi4py import MPI

from zoomy_core.uflsolver.host import UFLHost, gmsh_physical_names


class FiredrakeHost(UFLHost):
    """A gmsh mesh in Firedrake.  `path`: a `.msh` file with named physical groups for the
    boundary facets (the BC tags); the reader keeps their numbers as the boundary markers."""

    def __init__(self, path, comm=MPI.COMM_WORLD, gdim=2):
        self.mesh = fd.Mesh(str(path), dim=gdim, comm=comm)
        self.comm = self.mesh.comm
        self._ids = gmsh_physical_names(str(path), self.mesh.topological_dimension - 1)
        self._spaces, self._outputs = {}, {}
        self._measures = {kind: fd.Measure(kind, domain=self.mesh) for kind in ("dx", "dS", "ds")}

    @property
    def dimension(self):
        return self.mesh.geometric_dimension

    @property
    def n_owned(self):
        return self.mesh.cell_set.size

    def dg0(self, rows):
        if rows not in self._spaces:
            self._spaces[rows] = fd.VectorFunctionSpace(self.mesh, "DG", 0, dim=rows)
        return self._spaces[rows]

    def function(self, space, name=None):
        return fd.Function(space, name=name)

    def test_function(self, space):
        return fd.TestFunction(space)

    def constant(self, value, name=None):
        return fd.Constant(float(value))

    def set_constant(self, constant, value):
        constant.assign(float(value))

    def measure(self, kind, tag=None):
        m = self._measures[kind]
        return m if tag is None else m(int(tag))

    def spatial_coordinate(self):
        return fd.SpatialCoordinate(self.mesh)

    def facet_normal(self):
        return fd.FacetNormal(self.mesh)

    def facet_area(self):
        return ufl.FacetArea(self.mesh)

    def interpolate(self, expr, f):
        f.interpolate(expr)

    def assembler(self, form, unknown, space):
        out = fd.Cofunction(space.dual())
        rows = space.value_size
        # `fd.assemble(form)` runs the Python form preprocessing (`expand_derivatives`,
        # `compute_form_data`) on every call and builds a new form, so Firedrake's per-form
        # assembler cache never hits (81% of a VAM step).  The assembler built once preprocesses
        # once and keeps its compiled kernels and parloops; each call only re-reads the
        # coefficients.
        form_assembler = get_assembler(form)

        def assemble():
            form_assembler.assemble(tensor=out)
            return out.dat.data_ro_with_halos.reshape(-1, rows).copy()
        if unknown is None:
            value = assemble()
            return lambda: value.copy()
        return assemble

    def array(self, f):
        return f.dat.data_with_halos.reshape(-1, f.function_space().value_size)

    def sync(self, f):
        # the halo rows were written from the same cell data on every rank; Firedrake still
        # refreshes them from their owners before the next kernel reads them
        f.dat.halo_valid = False

    def boundary_ids(self):
        return dict(self._ids)

    def reduce(self, value, op):
        return self.comm.allreduce(value, op={"min": MPI.MIN, "max": MPI.MAX,
                                               "sum": MPI.SUM}[op])
