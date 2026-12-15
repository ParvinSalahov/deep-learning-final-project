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
      <ChevronRight size={15} />
      {category}
      <ChevronRight size={15} />
      {name}
    </div>
  );
}
