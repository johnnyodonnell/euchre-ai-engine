import { rankLabel } from "../../engine/game";
import type { Card as CardType } from "../../engine/game";
import { isRed, suitSymbol } from "../shared/labels";

interface CardProps {
  card?: CardType;
  faceDown?: boolean;
  // A dashed placeholder (an empty trick slot).
  empty?: boolean;
  small?: boolean;
  onClick?: () => void;
  dimmed?: boolean;
}

export default function Card({ card, faceDown, empty, small, onClick, dimmed }: CardProps) {
  const size = small ? " card--small" : "";
  if (empty) return <div className={`card card--empty${size}`} />;
  if (faceDown || !card) return <div className={`card card--face-down${size}`} />;

  const classes = ["card", size.trim(), isRed(card.suit) ? "card--red" : ""];
  if (onClick) classes.push("card--clickable");
  if (dimmed) classes.push("card--dimmed");
  const className = classes.filter(Boolean).join(" ");
  const suit = suitSymbol(card.suit);
  const face = (
    <>
      <span className="card__corner">
        <span className="card__rank">{rankLabel(card.rank)}</span>
        <span className="card__suit-small">{suit}</span>
      </span>
      <span className="card__suit">{suit}</span>
    </>
  );

  if (onClick) {
    return (
      <button type="button" className={className} onClick={onClick} aria-label={card.id}>
        {face}
      </button>
    );
  }
  return (
    <div className={className} aria-label={card.id}>
      {face}
    </div>
  );
}
