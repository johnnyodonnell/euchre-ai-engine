import { TARGET_SCORE, TEAM_NAMES } from "../../engine/game";

interface ScoreProps {
  score: [number, number];
  // Tricks each team has taken this hand.
  tricksWon: [number, number];
}

// Each team's tricks this hand next to its points, Ada and Boyd on top.
export default function Score({ score, tricksWon }: ScoreProps) {
  return (
    <table className="score">
      <thead>
        <tr>
          <th></th>
          <th>Tricks</th>
          <th>Points</th>
        </tr>
      </thead>
      <tbody>
        {([1, 0] as const).map((team) => (
          <tr key={team}>
            <th>{TEAM_NAMES[team]}</th>
            <td>{tricksWon[team]}</td>
            <td className="score__points">{score[team]}</td>
          </tr>
        ))}
      </tbody>
      <tfoot>
        <tr>
          <td colSpan={3}>Game to {TARGET_SCORE}</td>
        </tr>
      </tfoot>
    </table>
  );
}
