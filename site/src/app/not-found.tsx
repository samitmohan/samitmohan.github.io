import { DivergedLoss } from "@/components/DivergedLoss";
import { Page } from "@/components/Page";

export default function NotFound() {
  return (
    <Page>
      <p className="meta">404</p>
      <h1 className="page-title mt-2">This page diverged.</h1>
      <p className="mt-2">Loss went to NaN somewhere around here. Lower the learning rate.</p>
      <DivergedLoss />
    </Page>
  );
}
