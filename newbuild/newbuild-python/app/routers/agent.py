import json
import logging
from fastapi import APIRouter
from fastapi.responses import StreamingResponse
from app.core.schemas import AgentChatRequest, AgentChatResponse
from app.main import get_agent

logger = logging.getLogger(__name__)
router = APIRouter(tags=["Agent"])

@router.post("/ai/agent/chat", response_model=AgentChatResponse)
async def agent_chat(request: AgentChatRequest):
    agent = get_agent()
    if agent is None:
        return AgentChatResponse(code=500, msg="Agent 未初始化", data="")
    try:
        return await agent.run(request)
    except Exception as e:
        logger.exception("Agent chat failed")
        return AgentChatResponse(code=500, msg=str(e), data=f"Agent执行出错: {e}", finished=False)

@router.post("/ai/agent/chat/stream")
async def agent_chat_stream(request: AgentChatRequest):
    agent = get_agent()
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