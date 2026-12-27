import { useGame } from "./hooks/useGame";
// The table UI. Swap this one import to switch UIs: both take the same props
// (src/ui/shared/types.ts).
import Table from "./ui/foxlite/Table"; // or "./ui/poker/Table": the felt table
import LoadError from "./ui/shared/LoadError";

export default function App() {
  const { state, busy, failed, act, collect, next, newGame } = useGame();

  return (
    <>
      <Table
        state={state}
        busy={busy}
        onAct={act}
        onCollect={collect}
        onNext={next}
        onNewGame={newGame}
      />
      {failed && <LoadError />}
    </>
  );
}
