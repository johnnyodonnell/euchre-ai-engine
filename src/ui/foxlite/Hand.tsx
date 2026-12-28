import type { Card as CardType } from "../../engine/game";
import Card from "./Card";

interface HandProps {
  cards: CardType[];
  // Cards you can click now (to play or discard), the rest dimmed; null when no
  // card can be clicked (the bidding, or not your turn), which greys out and
  // locks the whole hand.
  playable: Set<string> | null;
  onPick: (card: CardType) => void;
}

export default function Hand({ cards, playable, onPick }: HandProps) {
  return (
    <div className={playable ? "hand" : "hand hand--locked"}>
      {cards.map((card) => {
        const canPick = playable?.has(card.id) ?? false;
        return (
          <Card
            key={card.id}
            card={card}
            onClick={canPick ? () => onPick(card) : undefined}
            dimmed={playable !== null && !canPick}
          />
        );
      })}
    </div>
  );
}
