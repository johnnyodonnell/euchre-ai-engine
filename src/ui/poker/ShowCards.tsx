import "./ShowCards.css";

interface ShowCardsProps {
  enabled: boolean;
  onToggle: () => void;
}

// The "Show cards" toggle (as in the poker apps): when on, the bots' cards are
// face up.
export default function ShowCards({ enabled, onToggle }: ShowCardsProps) {
  return (
    <button
      className={`show-cards ${enabled ? "on" : ""}`}
      onClick={(e) => {
        e.stopPropagation();
        onToggle();
      }}
    >
      Show cards
    </button>
  );
}
