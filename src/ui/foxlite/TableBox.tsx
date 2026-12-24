import type { Play } from "../../engine/game";
import Card from "./Card";

interface TableBoxProps {
  trick: Play[];
  trickWinner: number | null;
}

// The white table box: the trick in a staggered cross, each card in front of
// the seat that played it. A finished trick highlights the winner's slot.
export default function TableBox({ trick, trickWinner }: TableBoxProps) {
  return (
    <div className="table">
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
    </div>
  );
}
