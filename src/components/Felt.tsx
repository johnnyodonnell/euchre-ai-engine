import "./Felt.css";

// The rail and green felt oval (the poker apps' table). Everything on the
// table is positioned absolutely on the stage; this only draws the furniture.
export default function Felt() {
  return (
    <div className="table-rail">
      <div className="table-felt" />
    </div>
  );
}
