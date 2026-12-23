/** Preloaded template questionnaire shared with the backend evaluator.
 *
 * The JSON lives under `config/template_questionnaire.json`; the backend
 * `/template` and `/template/evaluate` endpoints load the same file, so the
 * preloaded UI template and its alignment metrics stay in sync.
 */
import rawTemplate from '../config/template_questionnaire.json';
import type { Questionnaire, SpeechChunk } from './api';

export interface TemplateQuestionnaireData {
  questionnaire: Questionnaire;
  source_chunks: SpeechChunk[];
}

export const TEMPLATE_QUESTIONNAIRE =
  rawTemplate as unknown as TemplateQuestionnaireData;
