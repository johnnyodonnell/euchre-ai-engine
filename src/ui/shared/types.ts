import type { Action, GameState } from "../../engine/game";

// The contract every table UI implements: App.tsx renders exactly one of them
// (src/ui/foxlite/Table or src/ui/poker/Table) with these props.
export interface TableProps {
  state: GameState;
  // True while the bots are moving (your controls stay off).
  busy: boolean;
  onAct: (action: Action) => void;
  // Clear a finished trick (a click anywhere).
  onCollect: () => void;
  // Deal the next hand after a result.
  onNext: () => void;
  onNewGame: () => void;
  // Show the bots' cards face up, and the toggle for it.
  faceUp: boolean;
  onToggleFaceUp: () => void;
}
