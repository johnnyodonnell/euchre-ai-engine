import type { Card as CardType } from "../../engine/game";
import Card from "./Card";

interface HandProps {
  cards: CardType[];
  // Not your turn: the hand dims and locks (as in fox-lite).
  locked: boolean;
  // Cards you can click now (to play or discard), the rest dimmed; null while
  // you bid, when no card is clicked.
  playable: Set<string> | null;
  onPick: (card: CardType) => void;
}

export default function Hand({ cards, locked, playable, onPick }: HandProps) {
  return (
    <div className={locked ? "hand hand--locked" : "hand"}>
      {cards.map((card) => {
        const canPick = !locked && (playable?.has(card.id) ?? false);
        return (
          <Card
            key={card.id}
            card={card}
            onClick={canPick ? () => onPick(card) : undefined}
            dimmed={!locked && playable !== null && !canPick}
          />
        );
      })}
    </div>
  );
}
