// The 72 cards the demo offers: Scarlet & Violet base (sv01), Double Rare and above.
// Built from the team's card catalog (sv01 rarity in Double Rare, Ultra Rare, Illustration Rare,
// Special Illustration Rare, Hyper Rare). The grader's own roster is wider (93: it also keeps plain
// Rares); the picker only shows cards that are in both, so the grader never refuses a pick.
import type { CardEntry } from "../api/types";

export interface RosterCard {
  card_id: string;
  number: string;
  name: string;
  rarity: string;
}

export const ROSTER: RosterCard[] = [
  { card_id: "sv01-019", number: "019", name: "Spidops ex", rarity: "double_rare" },
  { card_id: "sv01-032", number: "032", name: "Arcanine ex", rarity: "double_rare" },
  { card_id: "sv01-045", number: "045", name: "Gyarados ex", rarity: "double_rare" },
  { card_id: "sv01-065", number: "065", name: "Magnezone ex", rarity: "double_rare" },
  { card_id: "sv01-081", number: "081", name: "Miraidon ex", rarity: "double_rare" },
  { card_id: "sv01-086", number: "086", name: "Gardevoir ex", rarity: "double_rare" },
  { card_id: "sv01-088", number: "088", name: "Banette ex", rarity: "double_rare" },
  { card_id: "sv01-123", number: "123", name: "Great Tusk ex", rarity: "double_rare" },
  { card_id: "sv01-125", number: "125", name: "Koraidon ex", rarity: "double_rare" },
  { card_id: "sv01-131", number: "131", name: "Toxicroak ex", rarity: "double_rare" },
  { card_id: "sv01-143", number: "143", name: "Iron Treads ex", rarity: "double_rare" },
  { card_id: "sv01-158", number: "158", name: "Oinkologne ex", rarity: "double_rare" },
  { card_id: "sv01-199", number: "199", name: "Tarountula", rarity: "illustration_rare" },
  { card_id: "sv01-200", number: "200", name: "Dolliv", rarity: "illustration_rare" },
  { card_id: "sv01-201", number: "201", name: "Toedscool", rarity: "illustration_rare" },
  { card_id: "sv01-202", number: "202", name: "Scovillain", rarity: "illustration_rare" },
  { card_id: "sv01-203", number: "203", name: "Armarouge", rarity: "illustration_rare" },
  { card_id: "sv01-204", number: "204", name: "Slowpoke", rarity: "illustration_rare" },
  { card_id: "sv01-205", number: "205", name: "Clauncher", rarity: "illustration_rare" },
  { card_id: "sv01-206", number: "206", name: "Wiglett", rarity: "illustration_rare" },
  { card_id: "sv01-207", number: "207", name: "Dondozo", rarity: "illustration_rare" },
  { card_id: "sv01-208", number: "208", name: "Pachirisu", rarity: "illustration_rare" },
  { card_id: "sv01-209", number: "209", name: "Pawmot", rarity: "illustration_rare" },
  { card_id: "sv01-210", number: "210", name: "Drowzee", rarity: "illustration_rare" },
  { card_id: "sv01-211", number: "211", name: "Ralts", rarity: "illustration_rare" },
  { card_id: "sv01-212", number: "212", name: "Kirlia", rarity: "illustration_rare" },
  { card_id: "sv01-213", number: "213", name: "Fidough", rarity: "illustration_rare" },
  { card_id: "sv01-214", number: "214", name: "Greavard", rarity: "illustration_rare" },
  { card_id: "sv01-215", number: "215", name: "Riolu", rarity: "illustration_rare" },
  { card_id: "sv01-216", number: "216", name: "Sandile", rarity: "illustration_rare" },
  { card_id: "sv01-217", number: "217", name: "Klawf", rarity: "illustration_rare" },
  { card_id: "sv01-218", number: "218", name: "Mabosstiff", rarity: "illustration_rare" },
  { card_id: "sv01-219", number: "219", name: "Bombirdier", rarity: "illustration_rare" },
  { card_id: "sv01-220", number: "220", name: "Kingambit", rarity: "illustration_rare" },
  { card_id: "sv01-221", number: "221", name: "Starly", rarity: "illustration_rare" },
  { card_id: "sv01-222", number: "222", name: "Skwovet", rarity: "illustration_rare" },
  { card_id: "sv01-223", number: "223", name: "Spidops ex", rarity: "ultra_rare" },
  { card_id: "sv01-224", number: "224", name: "Arcanine ex", rarity: "ultra_rare" },
  { card_id: "sv01-225", number: "225", name: "Gyarados ex", rarity: "ultra_rare" },
  { card_id: "sv01-226", number: "226", name: "Magnezone ex", rarity: "ultra_rare" },
  { card_id: "sv01-227", number: "227", name: "Miraidon ex", rarity: "ultra_rare" },
  { card_id: "sv01-228", number: "228", name: "Gardevoir ex", rarity: "ultra_rare" },
  { card_id: "sv01-229", number: "229", name: "Banette ex", rarity: "ultra_rare" },
  { card_id: "sv01-230", number: "230", name: "Great Tusk ex", rarity: "ultra_rare" },
  { card_id: "sv01-231", number: "231", name: "Koraidon ex", rarity: "ultra_rare" },
  { card_id: "sv01-232", number: "232", name: "Toxicroak ex", rarity: "ultra_rare" },
  { card_id: "sv01-233", number: "233", name: "Iron Treads ex", rarity: "ultra_rare" },
  { card_id: "sv01-234", number: "234", name: "Oinkologne ex", rarity: "ultra_rare" },
  { card_id: "sv01-235", number: "235", name: "Arven", rarity: "ultra_rare" },
  { card_id: "sv01-236", number: "236", name: "Jacq", rarity: "ultra_rare" },
  { card_id: "sv01-237", number: "237", name: "Katy", rarity: "ultra_rare" },
  { card_id: "sv01-238", number: "238", name: "Miriam", rarity: "ultra_rare" },
  { card_id: "sv01-239", number: "239", name: "Penny", rarity: "ultra_rare" },
  { card_id: "sv01-240", number: "240", name: "Professor's Research (Professor Sada)", rarity: "ultra_rare" },
  { card_id: "sv01-241", number: "241", name: "Professor's Research (Professor Turo)", rarity: "ultra_rare" },
  { card_id: "sv01-242", number: "242", name: "Team Star Grunt", rarity: "ultra_rare" },
  { card_id: "sv01-243", number: "243", name: "Spidops ex", rarity: "special_illustration_rare" },
  { card_id: "sv01-244", number: "244", name: "Miraidon ex", rarity: "special_illustration_rare" },
  { card_id: "sv01-245", number: "245", name: "Gardevoir ex", rarity: "special_illustration_rare" },
  { card_id: "sv01-246", number: "246", name: "Great Tusk ex", rarity: "special_illustration_rare" },
  { card_id: "sv01-247", number: "247", name: "Koraidon ex", rarity: "special_illustration_rare" },
  { card_id: "sv01-248", number: "248", name: "Iron Treads ex", rarity: "special_illustration_rare" },
  { card_id: "sv01-249", number: "249", name: "Arven", rarity: "special_illustration_rare" },
  { card_id: "sv01-250", number: "250", name: "Jacq", rarity: "special_illustration_rare" },
  { card_id: "sv01-251", number: "251", name: "Miriam", rarity: "special_illustration_rare" },
  { card_id: "sv01-252", number: "252", name: "Penny", rarity: "special_illustration_rare" },
  { card_id: "sv01-253", number: "253", name: "Miraidon ex", rarity: "hyper_rare" },
  { card_id: "sv01-254", number: "254", name: "Koraidon ex", rarity: "hyper_rare" },
  { card_id: "sv01-255", number: "255", name: "Nest Ball", rarity: "hyper_rare" },
  { card_id: "sv01-256", number: "256", name: "Rare Candy", rarity: "hyper_rare" },
  { card_id: "sv01-257", number: "257", name: "Basic Lightning Energy", rarity: "hyper_rare" },
  { card_id: "sv01-258", number: "258", name: "Basic Fighting Energy", rarity: "hyper_rare" },
];

const ROSTER_IDS = new Set(ROSTER.map((c) => c.card_id));
export const inRoster = (cardId: string) => ROSTER_IDS.has(cardId);

/**
 * The grader's /v1/cards list narrowed to the roster, in roster order. If none of the grader's ids
 * match (a different id format), its list is shown unfiltered rather than an empty picker.
 */
export function rosterCards(fromApi: CardEntry[]): CardEntry[] {
  const byId = new Map(fromApi.map((c) => [c.card_id, c]));
  const kept = ROSTER.flatMap((r) => byId.get(r.card_id) ?? []);
  return kept.length ? kept : fromApi;
}

/** The roster as /v1/cards entries (the mock serves this). */
export const rosterEntries = (): CardEntry[] =>
  ROSTER.map((c) => ({ ...c, reference_url: `/v1/cards/${c.card_id}/reference` }));

/**
 * Public card pictures (no key needed), best first, for when the grader has no reference image:
 * TCGdex, then pokemontcg.io, so one host being down doesn't blank the cards.
 * "sv01-253" -> https://assets.tcgdex.net/en/sv/sv01/253/high.webp, https://images.pokemontcg.io/sv1/253.png
 */
export function publicImageUrls(cardId: string): string[] {
  const m = /^([a-z]+)(\d+)-(\d+)$/i.exec(cardId);
  if (!m) return [];
  const [, series, set, number] = m;
  return [
    `https://assets.tcgdex.net/en/${series}/${series}${set}/${number}/high.webp`,
    `https://images.pokemontcg.io/${series}${Number(set)}/${Number(number)}.png`,
  ];
}
