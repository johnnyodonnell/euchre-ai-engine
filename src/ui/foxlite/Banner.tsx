import { TEAM_NAMES, matchWinner } from "../../engine/game";
import type { GameState } from "../../engine/game";
import { resultHeadline } from "../shared/labels";

interface BannerProps {
  state: GameState;
  busy: boolean;
  onNext: () => void;
  onNewGame: () => void;
}

// Each team's tricks, points this hand and game total, Ada and Boyd on top.
function ResultTable({ state }: { state: GameState }) {
  const r = state.result!;
  return (
    <table className="banner__table">
      <thead>
        <tr>
          <th></th>
          <th>Tricks</th>
          <th>Points</th>
          <th>Game</th>
        </tr>
      </thead>
      <tbody>
        {([1, 0] as const).map((team) => (
          <tr key={team}>
            <th>{TEAM_NAMES[team]}</th>
            <td>{state.tricksWon[team]}</td>
            <td>+{r.scoringTeam === team ? r.points : 0}</td>
            <td>{state.score[team]}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

// Fox-lite's banner over the page: a scored hand (Next hand), a hand everyone
// passed on (Next hand), or the end of the game (New game).
export default function Banner({ state, busy, onNext, onNewGame }: BannerProps) {
  const stop = (e: React.MouseEvent) => e.stopPropagation();

  if (state.phase === "thrown-in") {
    return (
      <div className="banner" onClick={stop}>
        <h2 className="banner__title">Everyone passed</h2>
        <button className="btn" onClick={onNext} disabled={busy}>
          Next hand
        </button>
      </div>
    );
  }
  if (state.phase === "hand-over") {
    return (
      <div className="banner" onClick={stop}>
        <h2 className="banner__title">{resultHeadline(state)}</h2>
        <ResultTable state={state} />
        <button className="btn" onClick={onNext} disabled={busy}>
          Next hand
        </button>
      </div>
    );
  }
  if (state.phase === "match-over") {
    const title = matchWinner(state) === 0 ? "You and Partner win the game!" : "Ada and Boyd win the game";
    return (
      <div className="banner" onClick={stop}>
        <h2 className="banner__title">{title}</h2>
        <div className="banner__subtitle">{resultHeadline(state)}</div>
        <ResultTable state={state} />
        <button className="btn" onClick={onNewGame}>
          New game
        </button>
      </div>
    );
  }
  return null;
}
