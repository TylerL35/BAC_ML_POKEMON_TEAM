import { useEffect, useMemo, useState, type ImgHTMLAttributes } from "react";
import { referenceUrl } from "../api/client";
import { publicImageUrls } from "../lib/roster";

type Props = Omit<ImgHTMLAttributes<HTMLImageElement>, "src"> & { cardId: string };

/**
 * The card's picture: the grader's reference image first, then the public pictures in turn if the
 * grader has none (or isn't reachable), so a card in the picker never shows up blank.
 */
export function CardImage({ cardId, alt = "", ...rest }: Props) {
  const sources = useMemo(() => [referenceUrl(cardId), ...publicImageUrls(cardId)], [cardId]);
  const [attempt, setAttempt] = useState(0);
  useEffect(() => setAttempt(0), [cardId]);

  return (
    <img
      {...rest}
      alt={alt}
      src={sources[Math.min(attempt, sources.length - 1)]}
      onError={() => setAttempt((a) => (a + 1 < sources.length ? a + 1 : a))}
    />
  );
}
