import { useEffect, useState } from "react";
import type { Product, Profile } from "./catalog";

export type Ranking = { product_ids: string[]; latency_ms: number; fallback?: boolean };
export type Comparison = {
  shopper: Profile & { history: string[] };
  model_version: string; route: string; candidate_count: number; fallback: boolean;
  trending: Ranking; retrieval: Ranking; reranked: Ranking;
};

export async function api<T>(path: string, data?: object): Promise<T> {
  const response = await fetch("/api/" + path, data ? {
    method: "POST", headers: {"Content-Type":"application/json"}, body: JSON.stringify(data)
  } : {});
  const result = await response.json();
  if (!response.ok) throw new Error(result.error || "Service unavailable");
  return result;
}

export function useResult<T>(path: string, revision = 0) {
  const key = path + ":" + revision;
  const [state, setState] = useState<{key:string; data?:T; error?:string; ms?: number}>();
  useEffect(() => {
    if (!path) return;
    let active = true;
    const start = performance.now();
    api<T>(path).then(data => {
      if (active) setState({key, data, ms: performance.now()-start});
    }).catch(err => {
      if (active) setState({key, error: err.message});
    });
    return () => { active = false; };
  }, [key,path]);
  return state?.key === key ? state : undefined;
}

export function resolveItems(catalog: Product[], ids: string[]) {
  const byId = new Map(catalog.map(item => [item.id, item]));
  return ids.map(id => byId.get(id)).filter((p): p is Product => Boolean(p));
}
