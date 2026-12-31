import json
import logging
from fastapi import APIRouter, Request, HTTPException
from fastapi.responses import StreamingResponse
from app.core.schemas import AgentChatRequest, AgentChatResponse
from app.agents.react_agent import ReActAgent



logger = logging.getLogger(__name__)
router = APIRouter(tags=["Agent"])

def _get_agent(request: Request) -> ReActAgent | None:
    agent = getattr(
        request.app.state,
        "agent",
        None,
    )
    if agent is None:
        raise HTTPException(status_code=500, detail="Agent 未初始化")
    return agent

@router.post("/ai/agent/chat", response_model=AgentChatResponse)
async def agent_chat(request: AgentChatRequest, http_request: Request):
    agent = _get_agent(http_request)
    if agent is None:
        return AgentChatResponse(code=500, msg="Agent 未初始化", data="")
    try:
        return await agent.run(request)
    except Exception as e:
        logger.exception("Agent chat failed")
        return AgentChatResponse(code=500, msg=str(e), data=f"Agent执行出错: {e}", finished=False)

@router.post("/ai/agent/chat/stream")
async def agent_chat_stream(request: AgentChatRequest, http_request: Request):
    agent = _get_agent(http_request)
    if agent is None:
        return AgentChatResponse(code=500, msg="Agent 未初始化", data="")

    async def event_generator():
        try:
            async for event in agent.run_stream(request):
                event_type = event.get("event", "message")
                data = event.get("data", "")
                if isinstance(data, dict):
                    data = json.dumps(data, ensure_ascii=False)
                yield f"event: {event_type}\ndata: {data}\n\n"
        except Exception as e:
            logger.exception("Agent stream failed")
            yield f"event: error\ndata: {json.dumps({'message': str(e)}, ensure_ascii=False)}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")