"""movemesh_monitor_so.py with five fixed steps instead of one, for a hot start (test_state_oracle.py, deck
movemesh_monitor): the mesh moves a little in each step, and the monitor function carries state between them."""
from movemesh_monitor_so import *
name = "movemesh_monitor_steps"
tnList = [0.0] + [0.001 * i for i in range(1, 6)]
