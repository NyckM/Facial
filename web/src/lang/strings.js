// Every translation of Facial, as rows of [português, english, 简体中文]. See ../i18n.js.
import page from './rows_page.js';
import flow from './rows_flow.js';
import exporting from './rows_export.js';
import server from './rows_server.js';

export const ROWS = [...page, ...flow, ...exporting, ...server];
