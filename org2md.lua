-- Pandoc filter that turns README.org into the README.md shown on PyPI.
--
--   pandoc README.org -f org -t gfm --wrap=preserve --lua-filter=org2md.lua -o README.md
--
-- PyPI renders neither math nor definition lists, so the filter writes
-- math as Unicode and definition lists as bullet lists. It also restores
-- the #+TITLE as a level-1 heading, one level above the org sections.
-- Sections marked COMMENT are left out by pandoc itself.

-- Unicode form of every math fragment in README.org. A fragment missing
-- here stops the conversion, so new math cannot reach PyPI as raw LaTeX.
local MATH = {
  ['\\tau_{0}^{E}'] = 'τ₀ᴱ',
  ['\\delta_{1}'] = 'δ₁',
  ['\\pi'] = 'π',
  ['\\mathrm{ATE} = (1 - \\pi)\\,\\tau_{0}^{E} + \\pi\\,\\delta_{1}'] =
    'ATE = (1 − π) τ₀ᴱ + π δ₁',
}

function Math(el)
  local key = (el.text:gsub('^%s+', ''):gsub('%s+$', ''))
  local text = MATH[key]
  if not text then
    error('org2md.lua: add a Unicode form for the math fragment ' .. key)
  end
  return pandoc.Str(text)
end

-- "term :: definition" becomes "- term — definition"
function DefinitionList(el)
  local items = {}
  for _, item in ipairs(el.content) do
    local term, defs = item[1], item[2]
    local lead = pandoc.Inlines(term)
    lead:extend({pandoc.Space(), pandoc.Str('—'), pandoc.Space()})
    local blocks = pandoc.Blocks({})
    local first = defs[1] or pandoc.Blocks({})
    local rest_from = 1
    if first[1] and (first[1].t == 'Para' or first[1].t == 'Plain') then
      lead:extend(first[1].content)
      rest_from = 2
    end
    blocks:insert(pandoc.Plain(lead))
    for i = rest_from, #first do
      blocks:insert(first[i])
    end
    table.insert(items, blocks)
  end
  return pandoc.BulletList(items)
end

function Header(el)
  el.level = el.level + 1
  return el
end

function Pandoc(doc)
  if doc.meta.title then
    doc.blocks:insert(1, pandoc.Header(1, doc.meta.title))
  end
  return doc
end
