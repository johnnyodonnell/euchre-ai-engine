import { TARGET_SCORE, TEAM_NAMES } from "../../engine/game";

// Each team's points as fox-lite's score pills, Ada and Boyd on top.
export default function Score({ score }: { score: [number, number] }) {
  return (
    <div className="score">
      <div className="score__label">Score · to {TARGET_SCORE}</div>
      <div className="pill">
        {TEAM_NAMES[1]}: {score[1]}
      </div>
      <div className="pill">
        {TEAM_NAMES[0]}: {score[0]}
      </div>
    </div>
  );
}
