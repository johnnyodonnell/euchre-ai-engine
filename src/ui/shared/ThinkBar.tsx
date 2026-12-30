import "./think-bar.css";

// Next to a bot while it chooses its move, like in the poker apps. Each table's own
// styles say where it goes and what colour it is.
export default function ThinkBar({ name }: { name: string }) {
  return (
    <div className="think-bar" role="progressbar" aria-label={`${name} is thinking`}>
      <div className="think-bar__fill" />
    </div>
  );
}
