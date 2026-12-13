# GitHub and Zenodo release

1. Confirm author name/affiliation, permission to release all included code/data, and the proposed MIT license. Create a public GitHub repository named `spectral-leakage-growing-domains` at https://github.com/new. Do not initialize it with another README or license if uploading this complete folder.
2. Extract the ZIP. Upload the contents of the extracted repository folder (including `.zenodo.json` and `.gitignore`), or use Git/GitHub Desktop. The repository root must contain README.md and CITATION.cff, not another enclosing folder.
3. Sign into https://zenodo.org/ with GitHub and enable this repository in https://zenodo.org/account/settings/github/ (sync if needed). See https://help.zenodo.org/docs/vcs/enable-repository/.
4. On GitHub, create and publish a release with tag `v1.0.0`. Enable Zenodo **before** publishing the release. Zenodo archives the release and assigns its DOI. See https://help.zenodo.org/docs/vcs/archive-software/vcs-upload/.
5. Check the Zenodo record title, creator, license, software resource type and version. Copy the **version-specific DOI** into your manuscript data and code availability statement. Do not invent a DOI or use an unrelated article DOI. For subsequent corrections, publish a new release/version.

Alternative: deposit this ZIP directly on Zenodo as Software using the included metadata and reserve a DOI in the draft before publishing (https://help.zenodo.org/docs/deposit/describe-records/reserve-doi/). Do not publish both a manual deposit and a GitHub-integrated deposit for the same release; that creates duplicate records. A reserved DOI becomes registered only upon publication.

Suggested manuscript availability statement (replace the bracketed fields with verified links): The computational source code, numerical data and figure-generation scripts supporting this study are available at [GitHub repository URL] and archived at Zenodo ([version-specific DOI]).
