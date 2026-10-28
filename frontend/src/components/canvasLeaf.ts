export const LEAF_WIDTH = 380;
export const LEAF_COMPACT_HEIGHT = 380;
export const LEAF_EXPANDED_HEIGHT = 620;
export const LEAF_GAP = 16;
export const LEAF_MARGIN = 16;

export interface CanvasLeafPlacement {
  left: number;
  top: number;
  maxHeight: number;
}

export function leafPlacement(
  nodeRect: { left: number; top: number; width: number; height: number },
  contentWidth: number,
  contentHeight: number,
): CanvasLeafPlacement {
  const rightLeft = nodeRect.left + nodeRect.width + LEAF_GAP;
  const fitsRight = rightLeft + LEAF_WIDTH <= contentWidth - LEAF_MARGIN;
  const left = fitsRight
    ? rightLeft
    : Math.max(LEAF_MARGIN, nodeRect.left - LEAF_GAP - LEAF_WIDTH);
  const top = Math.max(
    LEAF_MARGIN,
    Math.min(nodeRect.top, contentHeight - LEAF_COMPACT_HEIGHT - LEAF_MARGIN),
  );
  const maxHeight = Math.max(240, contentHeight - top - LEAF_MARGIN);
  return { left, top, maxHeight };
}
