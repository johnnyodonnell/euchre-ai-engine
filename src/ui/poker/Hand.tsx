import type { Card as CardType } from "../../engine/game";
import Card from "./Card";
import { HAND_POS, at } from "./layout";
import "./Hand.css";

interface HandProps {
  cards: CardType[];
  // Cards that can be clicked now (to play or discard); null when it isn't
  // your turn, which locks the hand.
  playable: Set<string> | null;
  onPick: (card: CardType) => void;
  sittingOut: boolean;
}

export default function Hand({ cards, playable, onPick, sittingOut }: HandProps) {
  const classes = ["hand", playable ? "" : "locked", sittingOut ? "sitting-out" : ""]
    .filter(Boolean)
    .join(" ");
  return (
    <div className={classes} style={at(HAND_POS)}>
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
