from .files import register_file_tools
from .outputs import register_output_tools

def register_all(runtime):
    register_file_tools(runtime)
    register_output_tools(runtime)
