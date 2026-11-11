# Canvas-native agent leaves — design

Date: 2026-10-28
Status: approved 2026-10-28

## Intent

Replace the bottom **Open conversations** rail in the Workflow Studio with a
canvas-native leaf model. A conversation belongs to a node, not to a dock
strip below the canvas, and several open threads should read as tabs, the way
Obsidian treats leaves and tab groups.

Success: clicking **Interrogate** on a canvas card puts that agent's chat next
to the card, keeps the card marked as open, and lets the operator switch
between open agents without the page reflowing or losing which thread belongs
to which node. A spoken message can also be broadcast to every open agent
from the tab strip, the way a chair puts one question to the whole assembly.

## What the canvas already is

- `CanvasSpatialView` lays out the authored `.canvas` geometry inside a
  scrollable content box (`#workflow-spatial-view` → relative content div).
- Cards are **fit-scaled once** by `nodeRects`: 49% with six cards, 63% with
  three. A 380px card is 186–239px on screen.
- The scale is derived from the viewport's measured size, so anything that
  changes the canvas viewport's height re-fits and re-centers every card.
- Node drag updates `activeCanvasPositions`; the rects recompute, so anything
  positioned from a rect follows the card.
- Open state today is `openAgentChats: string[]`, and each card derives
  `chatOpen` from it. Transcripts live separately in `chats` keyed by agent id.
- `selected` is the RDF inspector's selection. `spatialFocusedId` is the
  spatial one. Neither is a safe identity for the open leaf: an empty-canvas
  click clears them (`focusSpatialNode(null)`), which must not close a chat.

## Constraint that shapes the design

The spec asks for leaves "rendering directly inside node boundaries". Rendering
the chat inside the scaled card would render it at 49–63%: 12px text becomes
6–7.5px, and a composer inside a 186px column is unusable. Obsidian avoids this
with the canvas **popover**: node content is read-only at canvas scale and the
full editor opens in a floating leaf next to, or above, the node.

So **node-anchored** here means: a leaf positioned in screen space against the
node's projected rect, at 100% scale. It scrolls with the canvas because it
lives in the same content box, and it follows the node when dragged.

## Design

### State (single source of truth)

- `openAgentChats: string[]` stays the only list of open threads; it already
  drives the card's `open` badge and ring.
- New `activeLeafId: string | null` is the visible leaf. It is deliberately
  **not** `selected` or `spatialFocusedId`: those track inspector focus and are
  cleared by an empty-canvas click, which should not close a conversation.
- `Interrogate` opens the agent (if needed), focuses its card for the
  inspector, and activates its leaf.
- Clicking a card whose leaf is open activates that leaf. Clicking a card with
  no leaf keeps today's meaning (focus/select only). Clicking empty canvas
  clears the inspector but leaves the leaf where it is.
- A canvas reload prunes `openAgentChats`, `expandedChats`,
  `spatialFocusedId` and `activeLeafId` the same way: a removed agent's leaf
  cannot outlive it.
- Closing the active tab activates its neighbour (prefer the tab to its left);
  closing the last tab leaves `activeLeafId` null and no leaf rendered.
- Transcripts stay in `chats`; closing a tab keeps the transcript, as today.
- No `node.data.isInterrogating` mirror: the node already renders its state
  from `openAgentChats`, and writing UI state into the `.canvas` file would
  make a view concern part of the authored document.

### Background work survives tab switches

`CanvasAgentChatOverlay`'s unmount effect cancels the server run, aborts the
stream and releases the microphone. With the dock, every open cell stayed
mounted, so a reply kept streaming while you looked at another card. A
single-slot leaf must not regress that.

Every open agent's leaf stays **mounted** in the canvas content box; only the
active one is visible, the rest carry `hidden`. Consequences, all deliberate:

- Switching tabs never aborts a reply, loses a draft, or clears a pending
  approval pause.
- Closing a tab is an explicit unmount, so it still cancels that agent's run —
  the same contract the dock cell had.
- `chats`, `expandedChats` and stream state need no new storage.

### Tab group

A tab strip overlays the top of the canvas stage, inside the `relative` host
that wraps `CanvasSpatialView` (`absolute top-2 left-2 right-2 z-20`), hidden
when `openAgentChats` is empty:

```
┌ Agentic Workflow Studio ────────────────────────────────┐
│ Obsidian spatial canvas    persona_cast  4 nodes …       │
├──────────────────────────────────────────────────────────┤
│ [ H × ][ W × ][ N × ]  [● Record] [■ Stop] [Close all]  │  ← floats over canvas
│ ┌──────────────┐                                        │
│ │ leaf: chat   │  ← anchored to its node, 100% scale    │
│ │  380 × 620   │                                        │
│ └──────────────┘            (inspector column right)    │
└──────────────────────────────────────────────────────────┘
```

- It is an **overlay, not an in-flow row**, so it never changes the canvas
  viewport's measured height. The fit scale therefore does not change when
  tabs open, close or switch — the round-1 complaint does not come back
  through a new door.
- Tab = agent label, close ×, `aria-selected`, active styling. Horizontal
  scroll when the strip overflows.
- Ids: `#spatial-agent-tabs`, `#spatial-agent-tab-<id>`,
  `#spatial-agent-tab-close-<id>`, `#spatial-tabs-close-all`.
- `Close all` moves from the dock into the strip.
- Cost: the strip floats over the top margin of the canvas. That margin exists
  because the fit centers the content; the reveal below reserves the strip's
  height so a leaf never hides under it.

### Anchored leaf

- New component `AgentCanvasLeaf`, rendered inside `CanvasSpatialView`'s
  content box through a render prop, one wrapper per open agent
  (`renderLeaf(agentId, rect, active)`), so it inherits canvas scroll and
  stays aligned while nodes are dragged.
- The wrapper positions the 380px leaf to the right of the node's projected
  rect when it fits inside the content box, otherwise to the left; top aligned
  with the node, clamped inside the content box. 16px gap. 100% scale
  regardless of canvas scale.
- Height: 380 compact / 620 expanded, capped by the viewport; the overlay's
  existing minimize/expand control keeps driving `expandedChats`.
- `CanvasAgentChatOverlay` is reused as the body, so save prompt, status pill,
  streaming, pause/continue, dictation and the close button all keep working.
  Its close button closes the tab.
- Ids: `#agent-canvas-leaf` on the active panel,
  `#agent-canvas-leaf-<id>` on each wrapper.
- **Reveal**: activating a leaf (Interrogate, tab click, deep link) scrolls
  `#workflow-spatial-view` minimally so the leaf is fully visible, reserving
  the tab strip's height at the top. Dragging a node does not auto-scroll;
  the leaf just follows.

### Global broadcast recording

Two buttons sit in the tab strip on the same row as **Close all**:
**Record** (`#spatial-broadcast-record`, mic icon) and **Stop recording**
(`#spatial-broadcast-stop`, square icon), with an elapsed-time readout and a
`Transcribing…` state (`#spatial-broadcast-status`).

- **Active agents** = agents with an open leaf (a tab). Those leaves stay
  mounted, so every one can take the broadcast even while hidden. With no
  open leaves both buttons are disabled.
- Record opens **one microphone stream for the whole studio**, not one per
  leaf, reusing the composer's dictation pipeline: `MediaRecorder` →
  `api.transcribeAudio` → `POST /api/discourse/canvas-agent-chat/transcribe`.
  Same maximum-duration cutoff and device release as the composer mic.
- Stop ends the recording, uploads it, and on a non-empty transcript
  broadcasts that text **once** to every open leaf. Each leaf appends it as
  the user's turn and starts its normal streamed reply with its own run id,
  pause/continue and cancel.
- A leaf that is still streaming when a broadcast arrives **queues** it and
  sends it when its current turn settles, so a slow agent is never silently
  skipped. Closing that leaf drops its queued broadcast.
- "Terminate" ends the recording and delivery, not the agents' replies:
  replies are ordinary runs and stay individually pausable and cancellable
  in their leaves.
- Empty or too-short recordings, denied microphone permission and
  transcription failures go to the studio log and return the buttons to
  idle; nothing fails silently.
- Recording dies with the spatial stage (switching to the RDF view unmounts
  it), exactly as the old dock's cells did.

No backend change: the browser already owns each agent's transcript and
posts each turn separately. Implementation: a `SpatialBroadcastControls`
component owns the mic state and renders into the strip. The transcript is
lifted to `WorkflowStudio` as a sequence (`{ id, text }`) passed to every
leaf; each leaf sends it once, tracked by sequence id.
`CanvasAgentChatOverlay.send` gains an optional text argument so a broadcast
never has to write into a hidden composer's draft.

### Inspector

- The spatial inspector becomes **prompt-only**: its chat action opens or
  activates the anchored leaf instead of hosting a second composer over the
  same transcript. Two mounted composers for one agent could interleave sends
  and deltas.
- The RDF view is untouched: no canvas leaves exist there, so its inspector
  keeps the prompt/chat toggle. `view` stays shared, but the spatial instance
  is passed `'prompt'` and an `onViewChange` that routes `'chat'` to the leaf.

### Fullscreen

The tab strip and leaf live inside the canvas stage, so they remain available
in fullscreen — which is where node-anchored chat is most useful. The
`!isFullscreen` guard on the old dock disappears with the dock, and entering
or leaving fullscreen no longer unmounts a running reply.

### Removals

- `#spatial-chat-dock` section, the 380px rail, its reveal arithmetic
  (`openSpatialChat`'s scroll block), and the `Close all` button there.
- Nothing else: the RDF inspector and the deliberation views are untouched.

### Deep link (phase 2)

`location.hash = '#agent=<id>'` on activation (`history.replaceState`, no
history spam); restore on load once the canvas has loaded, opening the leaf if
the agent exists. Close-all clears it. No router exists in the SPA, so this is
a `hashchange` listener, not a routing change.

## Non-goals

- No Obsidian plugin API, no `WorkspaceLeaf`/URI registration. The app is a
  web reader/writer of `.canvas` files; these names are the design metaphor.
- No canvas zoom controls; the fit-once scale stays.
- No changes to agent endpoints, prompts, transcripts or the deliberation
  engine.
- No draggable/resizable leaf: its position is derived from the node.

## Calls made in review

Settled by the builder check; check these while reading:

1. **Active leaf is explicit state** (`activeLeafId`), not `selected`.
2. **Every open leaf stays mounted**, hidden unless active, so replies keep
   streaming and drafts survive tab switches; closing a tab still cancels.
3. **The tab strip is an overlay**, so the fit scale never changes when tabs
   open or close.
4. **The spatial inspector is prompt-only**; the leaf is the one chat surface
   per agent on the canvas. RDF keeps its inspector chat.
5. **Fullscreen keeps tabs and leaf**, and no longer aborts a running reply.
6. **Record and Stop are two buttons**, not a toggle, on the Close all row;
   Record needs at least one open leaf and never opens tabs on its own.
7. **A broadcast is queued for a leaf that is still streaming** and sent when
   that turn settles, so no active agent silently misses it.

## Settled on approval

Both open items were settled by approving the design as recommended:

- The leaf is rendered in screen space at 100%, anchored beside the node's
  projected rect, not nested in the scaled card.
- **Stop recording** ends the recording and delivers the broadcast; it does
  not cancel the agents' in-flight replies, which stay individually pausable
  and cancellable in their leaves.

## Phases

1. Tab strip + anchored leaf + keep-mounted leaves + global broadcast +
   remove the dock (this change).
2. Hash deep link and restore.
3. Optional: hover preview (Obsidian's node popover) for closed agents.
