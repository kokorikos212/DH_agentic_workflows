"""ToolRegistry: single registration and dispatch point for studio tools.

Routers import ``TOOL_REGISTRY`` for the LLM tool manifest and dispatch every
tool call through it; adding a capability is one ``register(...)`` line in
this module plus one new tool file under ``src/agent/tools/``.
"""

from typing import Any, Dict, List

from pydantic import ValidationError

from .base_tool import BaseAgentTool
from .tools import (
    AnalyzeQuerySliceNlpTool,
    ChannelPlaylistsTool,
    CompareSpeakersNlpTool,
    DescribeGraphTool,
    DownloadVideoTool,
    ExperimentAgentSearchTool,
    ExperimentCreateScenarioTool,
    ExperimentDeleteTool,
    ExperimentInventoryTool,
    ExperimentPreviewTool,
    ExperimentSchemaDetailTool,
    HarvestTool,
    IngestEuroparlSpeakerTool,
    InspectSpeechNlpTool,
    ListDirectoryTool,
    OpenViewTool,
    PlatformCapabilitiesTool,
    ProjectDeleteTool,
    ProjectWriteTool,
    ParliamentGetDocumentTool,
    ParliamentSearchDocumentsTool,
    ParliamentSearchSessionsTool,
    ParliamentSearchTranscriptTool,
    PrepareComposerCollectionTool,
    QueryDatabaseTool,
    QueryDiscourseGraphTool,
    ReadCurrentCorpusTool,
    ReadFileTool,
    RunDialogueExperimentTool,
    SearchEuroparlMepsTool,
    SearchParliamentSpeechesTool,
    SearchPersonaMemoryTool,
    SendMessageToAgentTool,
    StartCollectionDownloadTool,
    TranscribeAudioTool,
    VideoCommentsTool,
    WebFetchTool,
    WebSearchTool,
    WikipediaPageTool,
    WikipediaSearchTool,
    YouTubePlaylistInfoTool,
    YouTubeSearchTool,
)


class ToolRegistry:
    """Name → tool registry with schema generation and validated dispatch."""

    def __init__(self) -> None:
        self._tools: Dict[str, BaseAgentTool] = {}

    def register(self, tool: BaseAgentTool) -> None:
        self._tools[tool.name] = tool

    def names(self) -> set:
        return set(self._tools)

    def get_definitions(self) -> List[Dict[str, Any]]:
        """Function definitions for the LLM (OpenAI-compatible format)."""
        return [tool.to_openai_tool() for tool in self._tools.values()]

    def dispatch(self, name: str, user: str, project: str,
                 arguments: Dict[str, Any]) -> str:
        """Validate the LLM-provided arguments against the Pydantic schema
        and execute the tool inside the user/project sandbox.

        Soft failures (unknown tool, invalid arguments) return an error
        string the LLM can react to; real exceptions propagate so the agent
        loop can mark the call status as 'error'.
        """
        tool = self._tools.get(name)
        if tool is None:
            return f"Error: Tool '{name}' not found."
        try:
            validated = tool.args_schema(**arguments)
        except ValidationError as exc:
            return f"Error: invalid arguments for '{name}': {exc}"
        return tool.run(user=user, project=project, **validated.model_dump())


TOOL_REGISTRY = ToolRegistry()
TOOL_REGISTRY.register(QueryDatabaseTool())
TOOL_REGISTRY.register(ListDirectoryTool())
TOOL_REGISTRY.register(ReadFileTool())
TOOL_REGISTRY.register(DownloadVideoTool())
TOOL_REGISTRY.register(VideoCommentsTool())
TOOL_REGISTRY.register(HarvestTool())
TOOL_REGISTRY.register(TranscribeAudioTool())
TOOL_REGISTRY.register(ReadCurrentCorpusTool())
TOOL_REGISTRY.register(QueryDiscourseGraphTool())
TOOL_REGISTRY.register(DescribeGraphTool())
TOOL_REGISTRY.register(ChannelPlaylistsTool())
# Web research, keyless YouTube search, and the composer-collection workflow.
TOOL_REGISTRY.register(WebSearchTool())
TOOL_REGISTRY.register(WebFetchTool())
TOOL_REGISTRY.register(WikipediaSearchTool())
TOOL_REGISTRY.register(WikipediaPageTool())
TOOL_REGISTRY.register(YouTubeSearchTool())
TOOL_REGISTRY.register(YouTubePlaylistInfoTool())
TOOL_REGISTRY.register(PrepareComposerCollectionTool())
TOOL_REGISTRY.register(StartCollectionDownloadTool())
# Hellenic Parliament: transparency Open Data search, document download, and
# the plenary session/transcript archive.
TOOL_REGISTRY.register(ParliamentSearchDocumentsTool())
TOOL_REGISTRY.register(ParliamentGetDocumentTool())
TOOL_REGISTRY.register(ParliamentSearchSessionsTool())
TOOL_REGISTRY.register(ParliamentSearchTranscriptTool())
# European Parliament: name resolution and per-agent speech-memory ingestion.
TOOL_REGISTRY.register(SearchEuroparlMepsTool())
TOOL_REGISTRY.register(IngestEuroparlSpeakerTool())
# Screen-2 analyst tools: NER, topic-slice stylometry and speaker contrast.
TOOL_REGISTRY.register(InspectSpeechNlpTool())
TOOL_REGISTRY.register(AnalyzeQuerySliceNlpTool())
TOOL_REGISTRY.register(CompareSpeakersNlpTool())
# Screen-2 Research Workbench retrieval: the same corpus/filters the UI uses.
TOOL_REGISTRY.register(SearchParliamentSpeechesTool())
TOOL_REGISTRY.register(RunDialogueExperimentTool())
# Experiment inventory, authoring, safe cleanup and UI navigation.
TOOL_REGISTRY.register(PlatformCapabilitiesTool())
TOOL_REGISTRY.register(ExperimentInventoryTool())
TOOL_REGISTRY.register(ExperimentSchemaDetailTool())
TOOL_REGISTRY.register(ExperimentAgentSearchTool())
TOOL_REGISTRY.register(ExperimentPreviewTool())
TOOL_REGISTRY.register(ExperimentCreateScenarioTool())
TOOL_REGISTRY.register(ExperimentDeleteTool())
TOOL_REGISTRY.register(OpenViewTool())
# Broad, verified project mutation escape hatches (sandboxed).
TOOL_REGISTRY.register(ProjectWriteTool())
TOOL_REGISTRY.register(ProjectDeleteTool())
# Local persona memory: scoped retrieval over the project's embedded Qdrant.
TOOL_REGISTRY.register(SearchPersonaMemoryTool())
# Private messages between persona agents: every chat surface (the canvas
# persona turn and the platform agent loop) offers the same capability.
TOOL_REGISTRY.register(SendMessageToAgentTool())
