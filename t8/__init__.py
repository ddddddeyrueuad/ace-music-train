"""ACE Music Flash | ComfyUI v3 extension."""


async def comfy_entrypoint():
    from server import PromptServer

    from .amf.host import register
    from .amf.nodes import Extension

    register(PromptServer.instance)
    return Extension()
