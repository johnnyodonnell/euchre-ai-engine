// Fixed-size "stage" geometry, as in the poker apps: the whole stage is laid
// out in these design pixels and then scaled to fit the window (GameTable).
//
// Seats run clockwise from the human at the bottom, matching the engine:
//
//            2 Partner
//   1 Ada                3 Boyd
//            0 You

export const STAGE_WIDTH = 1340;
export const STAGE_HEIGHT = 940;

export interface Point {
  x: number;
  y: number;
}

// Center of each seat's name plate.
export const SEAT_POS: Point[] = [
  { x: 670, y: 852 },
  { x: 150, y: 470 },
  { x: 670, y: 160 },
  { x: 1190, y: 470 },
];

// Center of the card each seat plays to the trick.
export const TRICK_POS: Point[] = [
  { x: 670, y: 562 },
  { x: 508, y: 432 },
  { x: 670, y: 302 },
  { x: 832, y: 432 },
];

// Where the dealer button sits when that seat deals.
export const DEALER_POS: Point[] = [
  { x: 796, y: 852 },
  { x: 150, y: 530 },
  { x: 796, y: 160 },
  { x: 1190, y: 530 },
];

// Center of the human's hand, above the bottom plate.
export const HAND_POS: Point = { x: 670, y: 752 };
// The turned-up card (and the kitty under it) while bidding.
export const KITTY_POS: Point = { x: 670, y: 432 };
// A hand's result, in the middle of the felt.
export const RESULT_POS: Point = { x: 670, y: 432 };

export function at(p: Point): React.CSSProperties {
  return { left: p.x, top: p.y };
}
