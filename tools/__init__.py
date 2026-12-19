from config import WORKSPACE_DIR, OUTPUTS_DIR
from .files import register_file_tools
from .outputs import register_output_tools


def register_all(runtime, workspace=WORKSPACE_DIR, outputs=OUTPUTS_DIR):
    register_file_tools(runtime, workspace)
    register_output_tools(runtime, outputs)
