import { httpFetcher } from './gz';
import { StaticFiles, type GameData } from './source';

/** The app's data source: exported static files next to the page. */
export const data: GameData = new StaticFiles(httpFetcher(`${import.meta.env.BASE_URL}data/`));
