import { NAMES, TARGET_SCORE, TEAM_NAMES } from "../engine/game";
import type { Suit } from "../engine/game";
import { isRed, suitSymbol } from "./Card";
import "./SidePanels.css";

interface TrumpPanelProps {
  trump: Suit | null;
  maker: number | null;
  alone: boolean;
}

// Trump and who made it, at the stage's top left (once trump is made).
export function TrumpPanel({ trump, maker, alone }: TrumpPanelProps) {
  if (!trump || maker === null) return null;
  return (
    <div className="side-panel trump-panel">
      <div className="panel-title">Trump</div>
      <div className={`trump-suit ${isRed(trump) ? "red" : "black"}`}>{suitSymbol(trump)}</div>
      <div className="trump-maker">
        {NAMES[maker]} called it{alone ? " alone" : ""}
      </div>
    </div>
  );
}

interface ScorePanelProps {
  score: [number, number];
  tricks: [number, number];
}

// Team tricks this hand and points this game, at the stage's top right.
export function ScorePanel({ score, tricks }: ScorePanelProps) {
  return (
    <div className="side-panel score-panel">
      <div className="score-row score-head">
        <span />
        <span>Tricks</span>
        <span>Points</span>
      </div>
      {[0, 1].map((team) => (
        <div key={team} className="score-row">
          <span className="score-team">{TEAM_NAMES[team]}</span>
          <span>{tricks[team]}</span>
          <span className="score-points">{score[team]}</span>
        </div>
      ))}
      <div className="panel-note">Game to {TARGET_SCORE}</div>
    </div>
  );
}
