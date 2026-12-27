import "./load-error.css";

// Shown over the table when the bots' network can't load. The bots never fall
// back to random moves. Trying again reloads the page, because the runtime
// can't restart after a failed start.
export default function LoadError() {
  return (
    <div className="load-error" role="alertdialog" aria-labelledby="load-error-title">
      <div className="load-error__box">
        <h2 id="load-error-title">The bots couldn't load</h2>
        <p>Check your connection, then try again.</p>
        <button type="button" autoFocus onClick={() => window.location.reload()}>
          Try again
        </button>
      </div>
    </div>
  );
}
