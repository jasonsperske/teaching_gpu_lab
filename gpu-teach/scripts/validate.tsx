import { validate } from './groundTruth';

if (!validate()) throw new Error('RTX3080 preset no longer matches ground-truth/results/rtx3080.json');
