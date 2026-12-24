import { useState } from "react";
import { useGame } from "./hooks/useGame";
import GameTable from "./components/GameTable";

const SHOW_CARDS_KEY = "euchre-show-cards";

function loadShowCards(): boolean {
  try {
    return localStorage.getItem(SHOW_CARDS_KEY) === "1";
  } catch {
    return false;
  }
}

export default function App() {
  const { state, busy, act, collect, next, newGame } = useGame();
  const [showCards, setShowCards] = useState(loadShowCards);

  const toggleShowCards = () => {
    const on = !showCards;
    setShowCards(on);
    try {
      localStorage.setItem(SHOW_CARDS_KEY, on ? "1" : "0");
    } catch {
      // storage unavailable: the toggle still works for this page
    }
  };

  return (
    <GameTable
      state={state}
      busy={busy}
      onAct={act}
      onCollect={collect}
      onNext={next}
      onNewGame={newGame}
      faceUp={showCards}
      onToggleFaceUp={toggleShowCards}
    />
  );
}
