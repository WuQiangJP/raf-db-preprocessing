# NOTICE — dataset terms and attribution

This repository contains **code only**. It does not contain, and its licence does not
cover, any RAF-DB image or annotation file.

## Dataset

**RAF-DB (Real-world Affective Faces Database)**

- Publisher: PRIS group, Beijing University of Posts and Telecommunications
- Authors: Shan Li, Weihong Deng, JunPing Du
- Official page: <http://www.whdeng.cn/RAF/model1.html>
- Paper: *Reliable Crowdsourcing and Deep Locality-Preserving Learning for Expression
  Recognition in the Wild*, CVPR 2017, pp. 2584–2593

### Terms, quoted from the publisher

- "The RAF database is available for **non-commercial research purposes only**."
- "You agree **not to** reproduce, duplicate, copy, sell, trade, resell or exploit for any
  commercial purposes, any portion of the images and any portion of derived data."
- "You agree **not to further copy, publish or distribute** any portion of the RAF database,"
  except copies for internal use at a single site within the same organisation.
- The publisher does not own the copyright to the images; they were collected from the
  internet.

### What this means for you

1. **Non-commercial research and education only.** Commercial use — including training a
   model that ships in a product — is outside the grant.
2. **Do not redistribute the images.** Do not commit them to a repository, do not attach
   them to a release, do not ship them inside a Docker image, and do not upload a derived
   dataset of the images. That includes resized, cropped or re-encoded copies.
3. **A mirror's licence label does not change the above.** Third-party copies on Kaggle or
   Hugging Face are redistributions the publisher's terms do not permit, whatever licence
   the uploader selected. Downloading from such a mirror for your own research does not
   grant you redistribution rights.
4. **Models and metrics are fine.** Publishing trained weights, embeddings and benchmark
   numbers is the normal research use. If your weights memorise images, treat the weights
   as derived data and check before releasing them.
5. **Attribute annotations are sensitive.** The archive labels gender, race and age range per
   subject. These are annotations about people. Aggregate them for fairness analysis; do not
   publish per-image attribute tables joined to identifiable faces.

6. **The metadata this tool generates is derived data.** `samples.csv`, `landmarks.csv`,
   `duplicates.json` and anything else emitted under `--out` are extractions of the archive's
   annotations. The publisher's terms forbid distributing "any portion of the images **and any
   portion of derived data**", so those files may not be committed, published or shared. They
   are gitignored here for that reason. Keep them local to your own download.

### The official access channel

The publisher asks for a university-affiliated email address and issues an archive password
by mail. The request template is on the official page. As of this writing the page no longer
carries self-service download links, so email is the only official route.

## This repository's own licence

The source code, tests and documentation in this repository are licensed under the MIT
Licence (see `LICENSE`). That licence covers **only** the original work in this repository.
It grants no rights to RAF-DB, to any image, or to any annotation file, and it does not
authorise redistribution of the dataset.

Note that `LICENSE` is the verbatim MIT text so that GitHub can detect it. The scope
limitation you are reading here is a clarification of intent, not an extra restriction on
the code itself.

If you publish work that used this code, cite the dataset authors (see `README.md`) and, if
convenient, link back to this repository.
