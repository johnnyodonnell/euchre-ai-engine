import { rankLabel } from "../engine/game";
import type { Card as CardType, Suit } from "../engine/game";
import "./Card.css";

const SUIT_SYMBOLS: Record<Suit, string> = {
  h: "♥",
  d: "♦",
  c: "♣",
  s: "♠",
};

export function suitSymbol(suit: Suit): string {
  return SUIT_SYMBOLS[suit];
}

export const isRed = (suit: Suit): boolean => suit === "h" || suit === "d";

interface CardProps {
  card?: CardType;
  faceDown?: boolean;
  size?: "sm" | "lg";
  // A clickable card in the human's hand.
  onClick?: () => void;
  // Not playable right now (shown dimmed).
  dimmed?: boolean;
  // The card that won the trick.
  lit?: boolean;
}

export default function Card({ card, faceDown, size = "lg", onClick, dimmed, lit }: CardProps) {
  if (faceDown || !card) {
    return <div className={`card card-${size} face-down`} />;
  }

  const classes = [
    "card",
    `card-${size}`,
    isRed(card.suit) ? "red" : "black",
    onClick ? "clickable" : "",
    dimmed ? "dimmed" : "",
    lit ? "lit" : "",
  ]
    .filter(Boolean)
    .join(" ");
  const suit = SUIT_SYMBOLS[card.suit];
  const face = (
    <>
      <span className="card-rank">{rankLabel(card.rank)}</span>
      <span className="card-suit-small">{suit}</span>
      <span className="card-suit-big">{suit}</span>
    </>
  );

  if (onClick) {
    return (
      <button type="button" className={classes} onClick={onClick} aria-label={card.id}>
        {face}
      </button>
    );
  }
  return (
    <div className={classes} aria-label={card.id}>
      {face}
    </div>
  );
}
