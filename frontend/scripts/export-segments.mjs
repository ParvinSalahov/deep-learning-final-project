// Windows exports nested RSC segments with a directory separator where
// Next's router expects a dot. Keep both paths for static hosting.
import { copyFileSync, existsSync, readdirSync } from "node:fs";
import { join, sep } from "node:path";

for (const path of readdirSync("out", {recursive:true})) {
  const [route, segment, page] = path.split(sep);
  if (!segment?.startsWith("__next.") || page !== "__PAGE__.txt") continue;
  const target = join("out",route,segment+"."+page);
  if (!existsSync(target)) copyFileSync(join("out",path),target);
}
