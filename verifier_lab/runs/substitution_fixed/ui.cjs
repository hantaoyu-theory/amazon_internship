const fs=require("node:fs"),assert=require("node:assert/strict")
const page=fs.readFileSync(__dirname+'/review.html','utf8')
const nodes={},location={hash:""}
class Element {
  constructor(){this.children=[];this.value='';this.textContent='';this.options=[]}
  replaceChildren(){this.children=[]}
  add(opt){this.options.push(opt)}
  append(item){this.children.push(item)}
  addEventListener(evt,fn){this[evt]=fn}
  click(){if(!this.disabled)this.onclick()}
}
function Option(label,value){this.label=label;this.value=value}
for(const m of page.matchAll(/ id="([^"]+)"/g))nodes[m[1]]=new Element()
nodes.filter.value='all'
nodes.data.textContent=page.split('id="data">')[1].split('</script>')[0]
const document={getElementById(id){assert.ok(id in nodes);return nodes[id]},createElement(){return new Element()},addEventListener(){}}
eval(page.split('<script>')[1].split('</script>')[0]+`
assert.equal(questions.length,150)
for(const [key,run] of checkpoints){
 nodes.b.value=key;nodes.filter.value='all';nodes.b.input()
 assert.equal(selected.length,150)
 for(let i=0;i<150;i++){
  assert.equal(position,i)
  assert.equal(nodes.panels.children.length,2)
  assert.ok(nodes.id.textContent.startsWith(questions[i].id))
  assert.ok(nodes.panels.children[1].children[1].textContent.includes(run.correct+"/150"))
  nodes.next.click()
 }
 assert.ok(nodes.next.disabled)
 for(const k of [...Object.keys(tests),'disputed']){
  nodes.filter.value=k;nodes.filter.input();assert.equal(nodes.detail.hidden,selected.length===0)
 }
}
nodes.filter.value="all";nodes.search.value=questions[20].id;nodes.search.input()
assert.equal(selected.length,1)
nodes.search.value="missing_text_query";nodes.search.input();assert(nodes.detail.hidden)
console.log('Verified reader',checkpoints.size,'checkpoints, all questions and filters')
`)
