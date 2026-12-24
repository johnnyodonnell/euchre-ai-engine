import { TEAM_NAMES } from "../../engine/game";
import type { Play } from "../../engine/game";
import Card from "./Card";

interface TableBoxProps {
  trick: Play[];
  trickWinner: number | null;
  tricksWon: [number, number];
}

const tricksLine = (team: 0 | 1, n: number) =>
  `${TEAM_NAMES[team]}: ${n} ${n === 1 ? "trick" : "tricks"}`;

// The white table box: each team's tricks this hand, and the trick in a
// staggered cross, each card in front of the seat that played it. A finished
// trick highlights the winner's slot.
export default function TableBox({ trick, trickWinner, tricksWon }: TableBoxProps) {
  return (
    <div className="table">
      <div className="table__tricks">{tricksLine(1, tricksWon[1])}</div>
      <div className="trick">
        {[2, 1, 3, 0].map((seat) => {
          const play = trick.find((p) => p.seat === seat);
          const classes = `trick__slot trick__slot--${seat}${trickWinner === seat ? " trick__slot--winner" : ""}`;
          return (
            <div key={seat} className={classes}>
              {play ? <Card card={play.card} /> : <Card empty />}
            </div>
          );
        })}
      </div>
      <div className="table__tricks">{tricksLine(0, tricksWon[0])}</div>
    </div>
  );
}
