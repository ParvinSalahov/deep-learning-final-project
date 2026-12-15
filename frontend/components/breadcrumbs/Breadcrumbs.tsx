import Link from "next/link";
import { ChevronRight } from "lucide-react";

export function Breadcrumbs({
  category,
  name,
}: {
  category: string;
  name: string;
}) {
  return (
    <div className="crumbs">
      <Link href="/">Shop</Link>
      <ChevronRight size={16} />
      {category}
      <ChevronRight size={16} />
      {name}
    </div>
  );
}
